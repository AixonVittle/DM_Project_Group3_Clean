"""Shared data, prediction and evaluation helpers for RQ1 experiments."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_CODE = PROJECT_ROOT / "05_experiments" / "evaluation_code"
if str(EVALUATION_CODE) not in sys.path:
    sys.path.insert(0, str(EVALUATION_CODE))

from evaluation import (  # noqa: E402
    BIO_LABELS,
    BIO_LABEL_IDS,
    ENTITY_TYPES,
    Span,
    bio_labels_to_spans,
    evaluate_by_partition,
    evaluate_predictions,
    flatten_metrics_row,
    make_per_class_rows,
)

DERIVED_BIO = PROJECT_ROOT / "05_experiments" / "derived_bio"
PROCESSED_DATA = PROJECT_ROOT / "02_processed_data"
DUPLICATE_ASSIGNMENTS = (
    PROJECT_ROOT / "04_audit_reports" / "DUPLICATE_ASSIGNMENTS.jsonl"
)
RESULTS_ROOT = PROJECT_ROOT / "05_experiments" / "rq1_results"

LABEL2ID = dict(BIO_LABEL_IDS)
ID2LABEL = {value: key for key, value in LABEL2ID.items()}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a UTF-8 JSONL file, ignoring blank lines and requiring objects."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def load_split(split: str, *, tokenized: bool = False) -> list[dict[str, Any]]:
    """Load the character-BIO or WordPiece-BIO records for one frozen split."""
    suffix = "bert_bio" if tokenized else "char_bio"
    return load_jsonl(DERIVED_BIO / f"{split}_{suffix}.jsonl")


def reference_span_dicts(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return reference spans as half-open character-offset dictionaries.

    Records may store spans directly or expose a BIO sequence that must be
    decoded first.  The returned ``end`` offset is exclusive throughout the
    evaluation code.
    """
    if "spans" not in record:
        return [
            span.as_dict()
            for span in bio_labels_to_spans(
                record["bio_labels"],
                tokens=record.get("tokens"),
                context=f"record {record.get('id')!r} BIO",
            )
        ]
    rows: list[dict[str, Any]] = []
    for span in record["spans"]:
        if isinstance(span, Span):
            rows.append(span.as_dict())
        else:
            rows.append(
                {
                    "start": int(span["start"]),
                    "end": int(span["end"]),
                    "entity_type": str(span["entity_type"]),
                }
            )
    return rows


def predictions_to_json(
    predictions: Iterable[Mapping[str, Any] | Span],
) -> list[dict[str, Any]]:
    """Serialize Span objects or span mappings into JSON-compatible rows."""
    rows: list[dict[str, Any]] = []
    for span in predictions:
        if isinstance(span, Span):
            rows.append(span.as_dict())
        else:
            row = {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            if "confidence" in span:
                row["confidence"] = float(span["confidence"])
            rows.append(row)
    return rows


def _legal_transition(previous_label: str, current_label: str) -> bool:
    """Return whether a BIO transition is syntactically legal."""
    if previous_label == "O":
        return current_label == "O" or current_label.startswith("B-")
    if current_label == "O" or current_label.startswith("B-"):
        return True
    if not current_label.startswith("I-"):
        return False
    previous_type = previous_label.split("-", 1)[1]
    current_type = current_label.split("-", 1)[1]
    return previous_label.startswith(("B-", "I-")) and previous_type == current_type


def constrained_viterbi(
    probabilities: Sequence[Sequence[float]],
    offsets: Sequence[Sequence[int]],
    *,
    text: str | None = None,
) -> list[int]:
    """Return the highest-probability legal BIO path for one record."""
    real_positions = [
        index
        for index, (start, end) in enumerate(offsets)
        if int(end) > int(start)
    ]
    if not real_positions:
        return []

    labels = list(BIO_LABELS)
    scores: dict[str, float] = {label: -math.inf for label in labels}
    scores["O"] = 0.0
    backpointers: list[dict[str, str]] = []
    previous_end: int | None = None

    for token_index in real_positions:
        start, end = map(int, offsets[token_index])
        token_probabilities = probabilities[token_index]
        next_scores: dict[str, float] = {}
        next_backpointers: dict[str, str] = {}
        for current in labels:
            emission = math.log(
                max(float(token_probabilities[LABEL2ID[current]]), 1e-12)
            )
            best_score = -math.inf
            best_previous = "O"
            for previous, previous_score in scores.items():
                if previous_score == -math.inf:
                    continue
                if not _legal_transition(previous, current):
                    continue
                if (
                    current.startswith("I-")
                    and previous_end is not None
                    and not _can_join_offsets(previous_end, start, text)
                ):
                    continue
                candidate = previous_score + emission
                if candidate > best_score:
                    best_score = candidate
                    best_previous = previous
            next_scores[current] = best_score
            next_backpointers[current] = best_previous
        scores = next_scores
        backpointers.append(next_backpointers)
        previous_end = end

    final = max(scores, key=scores.get)
    path = [final]
    for position in range(len(real_positions) - 2, -1, -1):
        path.append(backpointers[position + 1][path[-1]])
    path.reverse()
    return [LABEL2ID[label] for label in path]


def decode_probabilities_to_spans(
    probabilities: Sequence[Sequence[float]],
    offsets: Sequence[Sequence[int]],
    *,
    text: str | None = None,
) -> list[dict[str, Any]]:
    """Decode a legal BIO path and merge contiguous tokens into character spans."""
    real_positions = [
        index
        for index, (start, end) in enumerate(offsets)
        if int(end) > int(start)
    ]
    label_ids = constrained_viterbi(probabilities, offsets, text=text)
    spans: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    previous_end: int | None = None

    def close() -> None:
        nonlocal active
        if active is not None:
            active["confidence"] = round(
                active["_score_sum"] / max(active["_token_count"], 1), 6
            )
            active.pop("_score_sum", None)
            active.pop("_token_count", None)
            spans.append(active)
            active = None

    for token_index, label_id in zip(real_positions, label_ids):
        start, end = map(int, offsets[token_index])
        label = ID2LABEL[label_id]
        confidence = float(probabilities[token_index][label_id])
        if label == "O":
            close()
            previous_end = end
            continue

        prefix, entity_type = label.split("-", 1)
        if (
            prefix == "I"
            and active is not None
            and active["entity_type"] == entity_type
            and _can_join_offsets(previous_end, start, text)
        ):
            active["end"] = end
            active["_score_sum"] += confidence
            active["_token_count"] += 1
        else:
            close()
            active = {
                "start": start,
                "end": end,
                "entity_type": entity_type,
                "_score_sum": confidence,
                "_token_count": 1,
            }
        previous_end = end

    close()
    return spans


def _can_join_offsets(
    previous_end: int | None,
    start: int,
    text: str | None,
) -> bool:
    """Allow contiguous tokens and tokenizer gaps containing only whitespace."""
    if previous_end is None:
        return False
    if start == previous_end:
        return True
    return (
        text is not None
        and 0 <= previous_end < start <= len(text)
        and text[previous_end:start].isspace()
    )


def filter_predictions(
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    threshold: float,
) -> dict[str, list[dict[str, Any]]]:
    """Filter spans by confidence while preserving their original offsets."""
    return {
        record_id: [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in spans
            if float(span.get("confidence", 1.0)) >= threshold
        ]
        for record_id, spans in predictions_by_id.items()
    }


@lru_cache(maxsize=1)
def _duplicate_strata() -> dict[str, str]:
    """Build evaluation-only duplicate strata from the frozen audit ledger."""
    strata: dict[str, str] = {}
    for row in load_jsonl(DUPLICATE_ASSIGNMENTS):
        group_id = row.get("normalized_group_id")
        if group_id:
            value = (
                "cross_split_duplicate_group"
                if bool(row.get("cross_split"))
                else "within_split_duplicate_group"
            )
        else:
            value = "unique_or_not_grouped"
        strata[str(row["record_id"])] = value
    return strata


def evaluate_bundle(
    records: Sequence[dict[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    duplicate_strata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate one prediction bundle overall and under frozen partitions."""
    duplicate_strata = duplicate_strata or _duplicate_strata()
    overall = evaluate_predictions(records, predictions_by_id)
    by_source = evaluate_by_partition(
        records,
        predictions_by_id,
        lambda record: str(record["dataset_source"]),
    )
    by_length = evaluate_by_partition(
        records,
        predictions_by_id,
        lambda record: "<=10" if len(record["text"]) <= 10 else ">10",
    )
    by_duplicate = evaluate_by_partition(
        records,
        predictions_by_id,
        lambda record: duplicate_strata.get(
            str(record["id"]), "unique_or_not_grouped"
        ),
    )
    by_remedi_suffix = evaluate_by_partition(
        records,
        predictions_by_id,
        lambda record: (
            "remedi_demographic_suffix"
            if bool(record.get("is_remedi_demographic_suffix"))
            else "other"
        ),
    )
    return {
        "overall": overall,
        "by_source": by_source,
        "by_length": by_length,
        "by_duplicate_stratum": by_duplicate,
        "by_remedi_demographic_suffix": by_remedi_suffix,
    }


def evaluate_overall(
    records: Sequence[dict[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Evaluate only overall metrics for fast dev threshold selection."""
    return evaluate_predictions(records, predictions_by_id)


def summary_row(
    bundle: Mapping[str, Any],
    *,
    model_id: str,
    task_scope: str,
    split: str,
    threshold: float,
) -> dict[str, Any]:
    """Convert an overall evaluation result into a flat summary-table row."""
    row = flatten_metrics_row(
        bundle["overall"],
        baseline_id=model_id,
        task_scope=task_scope,
        split=split,
    )
    row["threshold"] = threshold
    return row


def per_class_rows(
    bundle: Mapping[str, Any],
    *,
    model_id: str,
    task_scope: str,
    split: str,
) -> list[dict[str, Any]]:
    """Convert per-entity metrics into table-ready rows."""
    return make_per_class_rows(
        bundle["overall"],
        baseline_id=model_id,
        task_scope=task_scope,
        split=split,
    )


def json_write(path: str | Path, value: Any) -> None:
    """Write a UTF-8 JSON document with stable, human-readable formatting."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def jsonl_write(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write mapping rows as UTF-8 JSONL."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def span_label_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count reference spans for every entity type in a record collection."""
    counts: Counter[str] = Counter()
    for record in records:
        for span in reference_span_dicts(record):
            counts[str(span["entity_type"])] += 1
    return {entity_type: counts[entity_type] for entity_type in ENTITY_TYPES}


def char_label_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count character-level BIO labels in a record collection."""
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(record["bio_labels"])
    return dict(sorted(counts.items()))


def prediction_partition_rows(
    records: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_id: str,
    task_scope: str,
    split: str,
    threshold: float,
    bundle: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Flatten source, length, duplicate, and suffix partitions into rows."""
    if bundle is None:
        bundle = evaluate_bundle(records, predictions_by_id)
    rows: list[dict[str, Any]] = []
    for partition_type, partitions in (
        ("source", bundle["by_source"]),
        ("length", bundle["by_length"]),
        ("duplicate_stratum", bundle["by_duplicate_stratum"]),
        ("remedi_suffix", bundle["by_remedi_demographic_suffix"]),
    ):
        for value, metrics in partitions.items():
            row = flatten_metrics_row(
                metrics,
                baseline_id=model_id,
                task_scope=task_scope,
                split=split,
            )
            row["partition_type"] = partition_type
            row["partition_value"] = value
            row["threshold"] = threshold
            rows.append(row)
    return rows


def prediction_confidence(spans: Sequence[Mapping[str, Any]]) -> float:
    """Return the mean token probability of the supplied predicted spans."""
    if not spans:
        return 1.0
    return sum(float(span.get("confidence", 1.0)) for span in spans) / len(spans)

