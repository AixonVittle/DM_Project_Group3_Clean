"""Phase 1: shared evaluator checks and dev-only baseline metrics."""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

from evaluation import (
    ENTITY_TYPES,
    EVALUATION_CONTRACT,
    Span,
    bio_labels_to_spans,
    class_confusion_rows,
    evaluate_by_partition,
    evaluate_predictions,
    flatten_metrics_row,
    make_per_class_rows,
    reference_spans,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DERIVED_BIO_DIR = PROJECT_ROOT / "05_experiments" / "derived_bio"
AUDIT_DIR = PROJECT_ROOT / "04_audit_reports"
PHASE0_DIR = PROJECT_ROOT / "05_experiments" / "evaluation_results" / "phase0"
OUTPUT_DIR = PROJECT_ROOT / "05_experiments" / "evaluation_results" / "phase1"
STATE_PATH = (
    PROJECT_ROOT / "05_experiments" / "evaluation_results" / "experiment_state.json"
)


def read_json(path: Path) -> Any:
    """Read one UTF-8 JSON artifact."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL and report the source line when a record is malformed."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number} is not valid JSON"
                ) from exc
    return rows


def write_json(path: Path, payload: Any) -> None:
    """Write stable, human-readable JSON and create parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write a union-schema CSV while rejecting an empty results set."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_duplicate_metadata() -> dict[str, dict[str, Any]]:
    """Index duplicate-audit rows by record ID for stratified reporting."""
    path = AUDIT_DIR / "DUPLICATE_ASSIGNMENTS.jsonl"
    metadata: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        metadata[row["record_id"]] = row
    return metadata


def make_metadata_by_id(
    records: list[dict[str, Any]],
    duplicate_metadata: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build source, length and duplicate metadata without altering records."""
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        record_id = record["id"]
        duplicate = duplicate_metadata.get(record_id)
        if duplicate is None:
            duplicate_stratum = "unique_or_not_grouped"
            group_size = 1
            cross_split = False
            group_id = f"UNIQUE::{record_id}"
        else:
            cross_split = bool(duplicate["cross_split"])
            duplicate_stratum = (
                "cross_split_duplicate_group"
                if cross_split
                else "within_split_duplicate_group"
            )
            group_size = int(duplicate["normalized_group_size"])
            group_id = duplicate["normalized_group_id"]

        if group_size == 1:
            group_size_bucket = "1"
        elif group_size == 2:
            group_size_bucket = "2"
        elif group_size <= 5:
            group_size_bucket = "3-5"
        else:
            group_size_bucket = "6+"

        result[record_id] = {
            "dataset_source": record["dataset_source"],
            "text_length": len(record["text"]),
            "length_bucket": "<=10" if len(record["text"]) <= 10 else ">10",
            "duplicate_stratum": duplicate_stratum,
            "duplicate_group_id": group_id,
            "duplicate_group_size": group_size,
            "duplicate_group_size_bucket": group_size_bucket,
            "cross_split_duplicate": cross_split,
        }
    return result


def train_category_prior(
    train_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Fit the majority-class prior using Train spans only."""
    counts = Counter()
    for record in train_records:
        for span in reference_spans(record):
            counts[span.entity_type] += 1
    if set(counts) != set(ENTITY_TYPES):
        raise ValueError(
            f"training span counts must contain all five classes, got {dict(counts)}"
        )
    majority_type, majority_count = max(
        counts.items(), key=lambda item: (item[1], item[0])
    )
    total = sum(counts.values())
    return {
        "counts": {entity_type: counts[entity_type] for entity_type in ENTITY_TYPES},
        "total_train_spans": total,
        "majority_entity_type": majority_type,
        "majority_count": majority_count,
        "majority_share": majority_count / total,
        "fit_split": "train",
    }


def all_o_predictions(
    records: list[dict[str, Any]],
) -> dict[str, list[Span]]:
    """Return the metric floor in which every record is left O-only."""
    return {record["id"]: [] for record in records}


def category_prior_predictions(
    records: list[dict[str, Any]],
    majority_entity_type: str,
) -> dict[str, list[Span]]:
    """Oracle-boundary type baseline; boundaries are copied from references."""
    predictions: dict[str, list[Span]] = {}
    for record in records:
        predictions[record["id"]] = [
            Span(
                start=span.start,
                end=span.end,
                entity_type=majority_entity_type,
            )
            for span in reference_spans(record)
        ]
    return predictions


def partition_rows(
    baseline_id: str,
    task_scope: str,
    split: str,
    partition_name: str,
    partition_results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten partitioned metrics into report-ready result rows."""
    rows: list[dict[str, Any]] = []
    for value, metrics in partition_results.items():
        row = flatten_metrics_row(
            metrics,
            baseline_id=baseline_id,
            task_scope=task_scope,
            split=split,
        )
        row[f"{partition_name}_value"] = value
        rows.append(row)
    return rows


def run_evaluator_self_tests() -> dict[str, Any]:
    """Check metric and BIO invariants before trusting experiment output."""
    gold_records = [
        {
            "id": "r1",
            "text": "宝宝三天",
            "tokens": ["宝", "宝", "三", "天"],
            "bio_labels": ["O", "O", "B-DURATION", "I-DURATION"],
            "spans": [{"start": 2, "end": 4, "entity_type": "DURATION"}],
        },
        {
            "id": "r2",
            "text": "没有IPI",
            "tokens": ["没", "有", "I", "P", "I"],
            "bio_labels": ["O", "O", "O", "O", "O"],
            "spans": [],
        },
    ]
    decoded = bio_labels_to_spans(gold_records[0]["bio_labels"])
    assert decoded == [Span(2, 4, "DURATION")]

    perfect = evaluate_predictions(
        gold_records,
        {
            "r1": [{"start": 2, "end": 4, "entity_type": "DURATION"}],
            "r2": [],
        },
    )
    assert perfect["strict_typed"]["f1"] == 1.0
    assert perfect["boundary_only"]["f1"] == 1.0
    assert perfect["o_only"]["record_false_positive_rate"] == 0.0

    wrong_type = evaluate_predictions(
        gold_records,
        {
            "r1": [{"start": 2, "end": 4, "entity_type": "REL_TIME"}],
            "r2": [],
        },
    )
    assert wrong_type["strict_typed"]["f1"] == 0.0
    assert wrong_type["boundary_only"]["f1"] == 1.0
    assert wrong_type["error_analysis"]["boundary_correct_type_wrong"] == 1

    false_positive = evaluate_predictions(
        gold_records,
        {
            "r1": [{"start": 2, "end": 4, "entity_type": "DURATION"}],
            "r2": [{"start": 0, "end": 2, "entity_type": "AGE"}],
        },
    )
    assert false_positive["o_only"]["false_positive_records"] == 1
    assert false_positive["o_only"]["record_false_positive_rate"] == 1.0

    repeated_offset_records = [
        {
            "id": "same-offset-1",
            "text": "三天",
            "tokens": ["三", "天"],
            "bio_labels": ["B-DURATION", "I-DURATION"],
            "spans": [{"start": 0, "end": 2, "entity_type": "DURATION"}],
        },
        {
            "id": "same-offset-2",
            "text": "三天",
            "tokens": ["三", "天"],
            "bio_labels": ["B-DURATION", "I-DURATION"],
            "spans": [{"start": 0, "end": 2, "entity_type": "DURATION"}],
        },
    ]
    repeated_offset = evaluate_predictions(
        repeated_offset_records,
        {
            "same-offset-1": [
                {"start": 0, "end": 2, "entity_type": "DURATION"}
            ],
            "same-offset-2": [
                {"start": 0, "end": 2, "entity_type": "DURATION"}
            ],
        },
    )
    assert repeated_offset["strict_typed"]["tp"] == 2
    assert repeated_offset["strict_typed"]["f1"] == 1.0

    multi_span_record = [
        {
            "id": "multi-span",
            "text": "昨天今天",
            "tokens": ["昨", "天", "今", "天"],
            "bio_labels": ["B-REL_TIME", "I-REL_TIME", "B-REL_TIME", "I-REL_TIME"],
            "spans": [
                {"start": 0, "end": 2, "entity_type": "REL_TIME"},
                {"start": 2, "end": 4, "entity_type": "REL_TIME"},
            ],
        }
    ]
    multi_span = evaluate_predictions(
        multi_span_record,
        {
            "multi-span": [
                {"start": 0, "end": 2, "entity_type": "REL_TIME"},
                {"start": 2, "end": 4, "entity_type": "REL_TIME"},
            ]
        },
    )
    assert multi_span["error_analysis"]["type_correct_boundary_wrong"] == 0

    return {
        "status": "PASS",
        "tests": [
            "BIO_DECODE",
            "STRICT_TYPED_MATCH",
            "BOUNDARY_ONLY_MATCH",
            "TYPE_CONFUSION",
            "O_ONLY_FALSE_POSITIVE_RATE",
            "RECORD_LOCAL_SAME_OFFSET_MATCH",
            "MULTI_SPAN_ERROR_ATTRIBUTION",
        ],
    }


def main() -> int:
    """Generate Phase 1 baselines and evaluator self-test evidence."""
    phase0_receipt_path = PHASE0_DIR / "PHASE0_COMPLETE.json"
    if not phase0_receipt_path.exists():
        raise FileNotFoundError(
            f"phase 0 receipt is missing: {phase0_receipt_path}"
        )
    phase0_receipt = read_json(phase0_receipt_path)
    if phase0_receipt.get("status") != "PASS":
        raise ValueError("phase 0 is not complete")
    if phase0_receipt.get("test_sealed") is not True:
        raise ValueError("test seal is not active")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    self_test = run_evaluator_self_tests()
    write_json(OUTPUT_DIR / "phase1_evaluator_self_tests.json", self_test)

    train_records = read_jsonl(DERIVED_BIO_DIR / "train_char_bio.jsonl")
    dev_records = read_jsonl(DERIVED_BIO_DIR / "dev_char_bio.jsonl")
    prior = train_category_prior(train_records)
    metadata_by_id = make_metadata_by_id(
        dev_records, load_duplicate_metadata()
    )

    prediction_sets = {
        "all_o": {
            "task_scope": "end_to_end_char_span_detection",
            "predictions": all_o_predictions(dev_records),
        },
        "category_prior_oracle_boundary": {
            "task_scope": "oracle_boundary_five_class_category_classification",
            "predictions": category_prior_predictions(
                dev_records, prior["majority_entity_type"]
            ),
        },
    }

    metrics_payload: dict[str, Any] = {
        "artifact": "phase1-dev-baselines",
        "created_at": created_at,
        "split": "dev",
        "test_sealed": True,
        "evaluator_contract": EVALUATION_CONTRACT,
        "category_prior_training": prior,
        "baselines": {},
    }
    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    length_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    duplicate_size_rows: list[dict[str, Any]] = []

    for baseline_id, config in prediction_sets.items():
        predictions = config["predictions"]
        task_scope = config["task_scope"]
        metrics = evaluate_predictions(dev_records, predictions)
        metrics_payload["baselines"][baseline_id] = {
            "task_scope": task_scope,
            "metrics": metrics,
        }
        summary_rows.append(
            flatten_metrics_row(
                metrics,
                baseline_id=baseline_id,
                task_scope=task_scope,
                split="dev",
            )
        )
        per_class_rows.extend(
            make_per_class_rows(
                metrics,
                baseline_id=baseline_id,
                task_scope=task_scope,
                split="dev",
            )
        )

        source_results = evaluate_by_partition(
            dev_records,
            predictions,
            lambda record: metadata_by_id[record["id"]]["dataset_source"],
        )
        source_rows.extend(
            partition_rows(
                baseline_id,
                task_scope,
                "dev",
                "dataset_source",
                source_results,
            )
        )

        length_results = evaluate_by_partition(
            dev_records,
            predictions,
            lambda record: metadata_by_id[record["id"]]["length_bucket"],
        )
        length_rows.extend(
            partition_rows(
                baseline_id,
                task_scope,
                "dev",
                "length_bucket",
                length_results,
            )
        )

        duplicate_results = evaluate_by_partition(
            dev_records,
            predictions,
            lambda record: metadata_by_id[record["id"]]["duplicate_stratum"],
        )
        duplicate_rows.extend(
            partition_rows(
                baseline_id,
                task_scope,
                "dev",
                "duplicate_stratum",
                duplicate_results,
            )
        )

        duplicate_size_results = evaluate_by_partition(
            dev_records,
            predictions,
            lambda record: metadata_by_id[record["id"]][
                "duplicate_group_size_bucket"
            ],
        )
        duplicate_size_rows.extend(
            partition_rows(
                baseline_id,
                task_scope,
                "dev",
                "duplicate_group_size_bucket",
                duplicate_size_results,
            )
        )

    write_json(OUTPUT_DIR / "phase1_dev_baselines.json", metrics_payload)
    write_csv(OUTPUT_DIR / "phase1_baseline_summary.csv", summary_rows)
    write_csv(OUTPUT_DIR / "phase1_per_class_metrics.csv", per_class_rows)
    write_csv(OUTPUT_DIR / "phase1_by_source.csv", source_rows)
    write_csv(OUTPUT_DIR / "phase1_by_length.csv", length_rows)
    write_csv(OUTPUT_DIR / "phase1_by_duplicate_stratum.csv", duplicate_rows)
    write_csv(
        OUTPUT_DIR / "phase1_by_duplicate_group_size.csv",
        duplicate_size_rows,
    )

    category_predictions = prediction_sets[
        "category_prior_oracle_boundary"
    ]["predictions"]
    write_csv(
        OUTPUT_DIR / "phase1_category_prior_confusion.csv",
        class_confusion_rows(dev_records, category_predictions),
    )

    all_o_summary = summary_rows[0]
    category_summary = summary_rows[1]
    phase1_summary = {
        "artifact": "phase1-complete",
        "created_at": created_at,
        "status": "PASS",
        "split": "dev",
        "test_sealed": True,
        "test_metrics_computed": False,
        "evaluator_self_tests": self_test,
        "baseline_results": {
            "all_o": {
                "task_scope": all_o_summary["task_scope"],
                "strict_f1": all_o_summary["strict_f1"],
                "typed_span_macro_f1": all_o_summary["typed_span_macro_f1"],
                "boundary_f1": all_o_summary["boundary_f1"],
                "o_only_record_false_positive_rate": all_o_summary[
                    "o_only_record_false_positive_rate"
                ],
            },
            "category_prior_oracle_boundary": {
                "task_scope": category_summary["task_scope"],
                "strict_f1": category_summary["strict_f1"],
                "typed_span_macro_f1": category_summary[
                    "typed_span_macro_f1"
                ],
                "boundary_f1": category_summary["boundary_f1"],
                "o_only_record_false_positive_rate": category_summary[
                    "o_only_record_false_positive_rate"
                ],
            },
        },
        "outputs": {
            "baseline_json": str(OUTPUT_DIR / "phase1_dev_baselines.json"),
            "summary_csv": str(OUTPUT_DIR / "phase1_baseline_summary.csv"),
            "per_class_csv": str(OUTPUT_DIR / "phase1_per_class_metrics.csv"),
            "by_source_csv": str(OUTPUT_DIR / "phase1_by_source.csv"),
            "by_length_csv": str(OUTPUT_DIR / "phase1_by_length.csv"),
            "by_duplicate_stratum_csv": str(
                OUTPUT_DIR / "phase1_by_duplicate_stratum.csv"
            ),
            "by_duplicate_group_size_csv": str(
                OUTPUT_DIR / "phase1_by_duplicate_group_size.csv"
            ),
            "category_prior_confusion_csv": str(
                OUTPUT_DIR / "phase1_category_prior_confusion.csv"
            ),
        },
    }
    write_json(OUTPUT_DIR / "PHASE1_COMPLETE.json", phase1_summary)

    # Phase 0 files are immutable.  Do not mutate the frozen registry after its
    # hash has been recorded in phase0_freeze_manifest.json.
    write_json(
        STATE_PATH,
        {
            "artifact": "experiment-state",
            "updated_at": created_at,
            "phase0_status": "PASS",
            "phase1_status": "PASS",
            "experiments_started": False,
            "test_seal_active": True,
            "final_test_opened": False,
            "current_split": "dev",
            "next_stage": "RQ1-A train/dev model comparison",
        },
    )

    print(json.dumps(phase1_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

