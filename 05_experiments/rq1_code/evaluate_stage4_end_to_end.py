"""Evaluate the RQ1-C two-stage end-to-end IPI Span pipeline on Dev.

Stage 4 keeps each Stage 2 predicted character boundary, discards its predicted
entity type, reconstructs the reviewed three-turn context, and applies the
frozen Stage 3 category classifier.  Gold boundaries and gold entity types are
evaluation-only inputs and are never passed to Stage 3.

The sealed test split is never read by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from rq1_common import (
    evaluate_predictions,
    flatten_metrics_row,
    json_write,
    jsonl_write,
    load_jsonl,
    make_per_class_rows,
    prediction_partition_rows,
    reference_span_dicts,
)
from train_fixed_boundary_classifier import (
    LABELS,
    build_context_view,
    sha256_file,
    target_token_mask,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DEV = PROJECT_ROOT / "02_processed_data" / "dev.jsonl"
DERIVED_DEV_CONTEXT = (
    PROJECT_ROOT / "05_experiments" / "derived_context" / "dev_span_context.jsonl"
)
STAGE2_ROOT = PROJECT_ROOT / "05_experiments" / "rq1_results" / "stage2"
STAGE3_ROOT = PROJECT_ROOT / "05_experiments" / "rq1_results" / "stage3"
STAGE3_CLASSIFIER = (
    STAGE3_ROOT / "S3_medbert_context_linear" / "classifier.joblib"
)
LABEL_STATUS = "single_annotator_manually_verified_labels"


def build_parser() -> argparse.ArgumentParser:
    """Define the Stage 4 evaluation CLI and artifact overrides."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--stage2-root",
        type=Path,
        default=STAGE2_ROOT,
    )
    parser.add_argument(
        "--stage3-classifier",
        type=Path,
        default=STAGE3_CLASSIFIER,
    )
    parser.add_argument(
        "--medbert-path",
        type=Path,
        default=PROJECT_ROOT / "external_models" / "medbert-base-wwm-chinese",
    )
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into an existing non-empty output directory.",
    )
    return parser


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON document, tolerating a UTF-8 BOM."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write non-empty result rows to a UTF-8 CSV file."""
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def turn_projection(turn: Mapping[str, Any]) -> dict[str, str]:
    """Project raw source fields into the shared turn-context contract."""
    return {
        "speaker": str(turn.get("speaker", turn.get("role", ""))),
        "text": str(turn.get("sentence", "")),
    }


def load_dev_turn_context(
    dev_records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load raw turns only for record IDs present in the Dev split."""
    dev_ids = {str(record["id"]) for record in dev_records}
    dev_dialogue_ids = {
        str(record["dialogue_id"])
        for record in dev_records
        if str(record["dataset_source"]) == "IMCS21"
    }
    context: dict[str, dict[str, Any]] = {}

    imcs_path = (
        PROJECT_ROOT / "01_raw_inputs" / "IMCS21" / "dataset" / "dev.json"
    )
    dialogues = read_json(imcs_path)
    imcs_seen_dialogues = 0
    for dialogue_id, dialogue in dialogues.items():
        if str(dialogue_id) not in dev_dialogue_ids:
            continue
        imcs_seen_dialogues += 1
        turns = dialogue.get("dialogue", [])
        for turn_index, turn in enumerate(turns):
            record_id = f"{dialogue_id}:{turn.get('sentence_id', '')}"
            if record_id not in dev_ids:
                continue
            context[record_id] = {
                "dialogue_id": str(dialogue_id),
                "turn_index": turn_index,
                "turns": turns,
                "source": "IMCS21_dev.json",
            }

    remedi_path = PROJECT_ROOT / "01_raw_inputs" / "ReMeDi" / "ReMeDi-base.json"
    remedi_dialogues = read_json(remedi_path)
    remedi_seen_dialogues = 0
    for dialogue in remedi_dialogues:
        dialogue_id = str(dialogue.get("dialogue", ""))
        turns = dialogue.get("information", [])
        dialogue_has_dev_id = any(
            f"remedi:{dialogue_id}:{turn.get('turn', '')}" in dev_ids
            for turn in turns
        )
        if not dialogue_has_dev_id:
            continue
        remedi_seen_dialogues += 1
        for turn_index, turn in enumerate(turns):
            record_id = f"remedi:{dialogue_id}:{turn.get('turn', '')}"
            if record_id not in dev_ids:
                continue
            context[record_id] = {
                "dialogue_id": f"remedi:{dialogue_id}",
                "turn_index": turn_index,
                "turns": turns,
                "source": "ReMeDi-base.json",
            }

    missing = sorted(dev_ids - set(context))
    if missing:
        raise ValueError(
            f"{len(missing)} Dev records have no reconstructable raw context; "
            f"examples={missing[:10]}"
        )
    audit = {
        "dev_records": len(dev_records),
        "dev_records_with_raw_context": len(context),
        "imcs_dev_dialogues_read": imcs_seen_dialogues,
        "remedi_dialogues_read_for_dev_ids": remedi_seen_dialogues,
        "raw_context_sources": [
            "01_raw_inputs/IMCS21/dataset/dev.json",
            "01_raw_inputs/ReMeDi/ReMeDi-base.json",
        ],
        "test_records_read": 0,
    }
    return context, audit


def reconstruct_turns(
    record_id: str,
    raw_context: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, str] | None, dict[str, str] | None]:
    """Return the previous and next turns adjacent to a target record."""
    metadata = raw_context[record_id]
    turns = metadata["turns"]
    turn_index = int(metadata["turn_index"])
    previous_turn = (
        turn_projection(turns[turn_index - 1]) if turn_index > 0 else None
    )
    next_turn = (
        turn_projection(turns[turn_index + 1])
        if turn_index + 1 < len(turns)
        else None
    )
    return previous_turn, next_turn


def audit_dev_context_reconstruction(
    dev_records: Sequence[Mapping[str, Any]],
    raw_context: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Audit reconstructed context against frozen Dev records and sidecars."""
    records_by_id = {str(record["id"]): record for record in dev_records}
    context_by_record: dict[str, dict[str, Any]] = {}
    mismatches: list[dict[str, Any]] = []
    for record_id, record in records_by_id.items():
        previous_turn, next_turn = reconstruct_turns(record_id, raw_context)
        context_by_record[record_id] = {
            "previous_turn": previous_turn,
            "next_turn": next_turn,
        }
        raw_metadata = raw_context[record_id]
        raw_turn = raw_metadata["turns"][int(raw_metadata["turn_index"])]
        if str(raw_turn.get("sentence", "")) != str(record["text"]):
            mismatches.append(
                {
                    "record_id": record_id,
                    "field": "target_text",
                    "expected": record["text"],
                    "actual": raw_turn.get("sentence", ""),
                }
            )

    expected_rows = load_jsonl(DERIVED_DEV_CONTEXT)
    checked_rows = 0
    for row in expected_rows:
        record_id = str(row["record_id"])
        if record_id not in context_by_record:
            mismatches.append(
                {
                    "record_id": record_id,
                    "span_id": row.get("span_id"),
                    "field": "record_id",
                    "expected": "present_in_processed_dev",
                    "actual": "missing",
                }
            )
            continue
        record = records_by_id[record_id]
        span_start = int(row["span_start"])
        span_end = int(row["span_end"])
        if not (0 <= span_start < span_end <= len(record["text"])):
            mismatches.append(
                {
                    "record_id": record_id,
                    "span_id": row.get("span_id"),
                    "field": "span_offsets",
                    "expected": "valid",
                    "actual": [span_start, span_end],
                }
            )
            continue
        span_text = record["text"][span_start:span_end]
        if span_text != row["span_text"]:
            mismatches.append(
                {
                    "record_id": record_id,
                    "span_id": row.get("span_id"),
                    "field": "span_text",
                    "expected": row["span_text"],
                    "actual": span_text,
                }
            )
        reconstructed = context_by_record[record_id]
        expected_previous = row.get("previous_turn")
        expected_next = row.get("next_turn")
        if reconstructed["previous_turn"] != expected_previous:
            mismatches.append(
                {
                    "record_id": record_id,
                    "span_id": row.get("span_id"),
                    "field": "previous_turn",
                    "expected": expected_previous,
                    "actual": reconstructed["previous_turn"],
                }
            )
        if reconstructed["next_turn"] != expected_next:
            mismatches.append(
                {
                    "record_id": record_id,
                    "span_id": row.get("span_id"),
                    "field": "next_turn",
                    "expected": expected_next,
                    "actual": reconstructed["next_turn"],
                }
            )
        checked_rows += 1

    if mismatches:
        raise ValueError(
            f"Dev context reconstruction mismatch: {len(mismatches)} issues; "
            f"examples={mismatches[:5]}"
        )
    return context_by_record, {
        "existing_span_context_rows_checked": checked_rows,
        "span_rows_expected": len(expected_rows),
        "context_rows_exact_match": checked_rows == len(expected_rows),
        "target_text_exact_match": True,
        "span_offsets_reproduce_span_text": True,
        "previous_turn_exact_match": True,
        "next_turn_exact_match": True,
        "line_order_in_processed_dev_used": False,
        "mismatch_count": 0,
    }


def load_stage2_predictions(
    model_id: str,
    dev_records: Sequence[Mapping[str, Any]],
    stage2_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    model_dir = stage2_root / model_id
    prediction_path = model_dir / "dev_predictions.jsonl"
    metrics_path = model_dir / "metrics.json"
    rows = load_jsonl(prediction_path)
    expected_by_id = {str(record["id"]): record for record in dev_records}
    seen: set[str] = set()
    predictions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        record_id = str(row["id"])
        if record_id in seen:
            raise ValueError(f"{model_id}: duplicate prediction id {record_id}")
        if record_id not in expected_by_id:
            raise ValueError(f"{model_id}: prediction id outside Dev {record_id}")
        record = expected_by_id[record_id]
        if row["text"] != record["text"]:
            raise ValueError(f"{model_id}: prediction text mismatch {record_id}")
        gold = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in reference_span_dicts(record)
        ]
        if gold != row["gold_spans"]:
            raise ValueError(f"{model_id}: gold spans mismatch {record_id}")
        predictions[record_id] = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
                "stage2_confidence": float(span.get("confidence", 1.0)),
            }
            for span in row["predicted_spans"]
        ]
        seen.add(record_id)
    if seen != set(expected_by_id):
        missing = sorted(set(expected_by_id) - seen)
        raise ValueError(f"{model_id}: missing Dev predictions {missing[:5]}")

    metrics = read_json(metrics_path)
    if metrics.get("split") != "dev" or metrics.get("test_opened") is not False:
        raise ValueError(f"{model_id}: unexpected split/test status")
    metadata = {
        "model_id": model_id,
        "prediction_path": str(prediction_path.resolve()),
        "prediction_sha256": sha256_file(prediction_path),
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": sha256_file(metrics_path),
        "predicted_spans": sum(len(spans) for spans in predictions.values()),
        "record_count": len(predictions),
        "best_epoch": metrics.get("best_epoch"),
        "best_threshold": metrics.get("best_threshold"),
        "seed": metrics.get("seed"),
        "sampler_mode": metrics.get("sampler_mode"),
        "class_weight_mode": metrics.get("class_weight_mode"),
    }
    return predictions, metadata


def build_stage4_span_rows(
    model_id: str,
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    dev_records: Sequence[Mapping[str, Any]],
    reconstructed_context: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build Stage 4 rows from Stage 2 boundaries while discarding its category."""

    records_by_id = {str(record["id"]): record for record in dev_records}
    rows: list[dict[str, Any]] = []
    for record_id in sorted(predictions):
        record = records_by_id[record_id]
        previous_turn = reconstructed_context[record_id]["previous_turn"]
        next_turn = reconstructed_context[record_id]["next_turn"]
        for span_index, span in enumerate(
            sorted(
                predictions[record_id],
                key=lambda item: (int(item["start"]), int(item["end"])),
            )
        ):
            start = int(span["start"])
            end = int(span["end"])
            if not (0 <= start < end <= len(record["text"])):
                raise ValueError(
                    f"{model_id}: invalid predicted offsets {record_id} "
                    f"[{start},{end})"
                )
            span_text = record["text"][start:end]
            view = build_context_view(
                {
                    "span_id": f"{record_id}#stage2pred{span_index}",
                    "record_id": record_id,
                    "dataset_source": record["dataset_source"],
                    "entity_type": "__STAGE2_TYPE_DISCARDED__",
                    "target_sentence": record["text"],
                    "span_start": start,
                    "span_end": end,
                    "span_text": span_text,
                    "previous_turn": previous_turn,
                    "next_turn": next_turn,
                }
            )
            view["stage2_entity_type"] = str(span["entity_type"])
            view["stage2_confidence"] = float(span.get("stage2_confidence", 1.0))
            rows.append(view)
    return rows


def extract_stage3_embeddings(
    rows: Sequence[Mapping[str, Any]],
    *,
    medbert_path: Path,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract frozen Stage 3 context embeddings with an offset/truncation audit."""

    tokenizer = AutoTokenizer.from_pretrained(medbert_path, local_files_only=True)
    model = AutoModel.from_pretrained(medbert_path, local_files_only=True)
    model.to(device)
    model.eval()
    embeddings: list[np.ndarray] = []
    max_tokens = 0
    over_limit_rows: list[dict[str, Any]] = []
    no_token_overlap: list[str] = []
    started = time.perf_counter()
    max_position_embeddings = int(model.config.max_position_embeddings)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [str(row["context_text"]) for row in batch],
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets_batch = encoded.pop("offset_mapping")
        sequence_length = int(encoded["input_ids"].shape[1])
        max_tokens = max(max_tokens, sequence_length)
        if sequence_length > max_position_embeddings:
            over_limit_rows.extend(
                {
                    "span_id": str(row["span_id"]),
                    "encoded_tokens": sequence_length,
                }
                for row in batch
            )
            raise ValueError(
                f"Stage 4 context requires {sequence_length} tokens, above "
                f"MedBERT limit {max_position_embeddings}; truncation is forbidden"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state.float()
        batch_vectors: list[np.ndarray] = []
        for row_index, row in enumerate(batch):
            offsets = [
                tuple(map(int, pair))
                for pair in offsets_batch[row_index].tolist()
            ]
            try:
                mask = target_token_mask(
                    offsets,
                    int(row["context_target_start"]),
                    int(row["context_target_end"]),
                ).to(device)
            except ValueError:
                no_token_overlap.append(str(row["span_id"]))
                raise
            pooled = hidden[row_index][mask].mean(dim=0)
            batch_vectors.append(pooled.cpu().numpy().astype(np.float32))
        embeddings.extend(batch_vectors)
    if no_token_overlap:
        raise ValueError(
            f"{len(no_token_overlap)} predicted Spans have no token overlap"
        )
    matrix = np.stack(embeddings)
    metadata = {
        "model_path": str(medbert_path.resolve()),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "device": device,
        "embedding_dimension": int(matrix.shape[1]),
        "max_encoded_tokens": int(max_tokens),
        "max_position_embeddings": max_position_embeddings,
        "over_512_rows": len(over_limit_rows),
        "no_token_overlap_rows": len(no_token_overlap),
        "truncation": False,
        "pooling": "mean of final-layer token states overlapping predicted Span",
        "encoder_frozen": True,
        "extraction_seconds": time.perf_counter() - started,
    }
    return matrix, metadata


def classify_stage4(
    model_id: str,
    stage2_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    span_rows: Sequence[Mapping[str, Any]],
    embeddings: np.ndarray,
    classifier: Any,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Apply the frozen Stage 3 category classifier to Stage 2 boundaries."""

    label_ids = np.asarray(classifier.predict(embeddings), dtype=np.int64)
    if hasattr(classifier, "predict_proba"):
        probabilities = np.asarray(classifier.predict_proba(embeddings))
        confidence = probabilities[np.arange(len(label_ids)), label_ids]
    else:
        confidence = np.ones(len(label_ids), dtype=np.float32)
    if len(label_ids) != len(span_rows):
        raise ValueError("Stage 4 classifier row count mismatch")

    by_record: dict[str, list[dict[str, Any]]] = {
        record_id: [] for record_id in stage2_predictions
    }
    detail_rows: list[dict[str, Any]] = []
    for row, label_id, score in zip(span_rows, label_ids, confidence):
        predicted_type = LABELS[int(label_id)]
        record_id = str(row["record_id"])
        target_sentence_start = int(row["target_sentence_start"])
        item = {
            "start": int(row["context_target_start"] - target_sentence_start),
            "end": int(row["context_target_end"] - target_sentence_start),
            "entity_type": predicted_type,
            "stage2_entity_type": str(row["stage2_entity_type"]),
            "stage3_confidence": float(score),
        }
        by_record[record_id].append(item)
        detail_rows.append(
            {
                "model_id": model_id,
                "record_id": record_id,
                "dataset_source": row["dataset_source"],
                "span_text": row["span_text"],
                "start": item["start"],
                "end": item["end"],
                "stage2_entity_type": row["stage2_entity_type"],
                "stage3_entity_type": predicted_type,
                "stage3_confidence": float(score),
            }
        )
    return by_record, detail_rows


def load_duplicate_strata() -> dict[str, str]:
    path = PROJECT_ROOT / "04_audit_reports" / "DUPLICATE_ASSIGNMENTS.jsonl"
    strata: dict[str, str] = {}
    for row in load_jsonl(path):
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


def error_decomposition(
    model_id: str,
    dev_records: Sequence[Mapping[str, Any]],
    stage2_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    stage4_predictions: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Separate boundary errors from category errors in end-to-end predictions."""

    counts: Counter[str] = Counter()
    detail_rows: list[dict[str, Any]] = []
    for record in dev_records:
        record_id = str(record["id"])
        gold = reference_span_dicts(record)
        stage2 = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in stage2_predictions[record_id]
        ]
        stage4 = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in stage4_predictions[record_id]
        ]
        stage2_by_boundary = {
            (span["start"], span["end"]): span["entity_type"] for span in stage2
        }
        stage4_by_boundary = {
            (span["start"], span["end"]): span["entity_type"] for span in stage4
        }
        gold_boundaries = {
            (int(span["start"]), int(span["end"])): str(span["entity_type"])
            for span in gold
        }
        counts["gold_spans"] += len(gold)
        counts["predicted_spans"] += len(stage4)

        for boundary, gold_type in gold_boundaries.items():
            stage2_type = stage2_by_boundary.get(boundary)
            stage4_type = stage4_by_boundary.get(boundary)
            if stage2_type is None:
                counts["stage2_boundary_false_negative"] += 1
                counts["false_negative"] += 1
                outcome = "false_negative_boundary"
            else:
                counts["boundary_matched_gold_spans"] += 1
                stage2_correct = stage2_type == gold_type
                stage4_correct = stage4_type == gold_type
                if stage2_correct:
                    counts["stage2_category_correct"] += 1
                else:
                    counts["stage2_category_error"] += 1
                if stage4_correct:
                    counts["stage4_strict_true_positive"] += 1
                else:
                    counts["stage4_category_error"] += 1
                if not stage2_correct and stage4_correct:
                    counts["s3_rescued"] += 1
                    outcome = "s3_rescued"
                elif stage2_correct and not stage4_correct:
                    counts["s3_regressed"] += 1
                    outcome = "s3_regressed"
                elif not stage2_correct and not stage4_correct:
                    counts["s3_still_wrong"] += 1
                    outcome = "s3_still_wrong"
                else:
                    counts["s3_unchanged_correct"] += 1
                    outcome = "correct"
            if outcome != "correct":
                detail_rows.append(
                    {
                        "model_id": model_id,
                        "record_id": record_id,
                        "dataset_source": record["dataset_source"],
                        "text": record["text"],
                        "gold_start": boundary[0],
                        "gold_end": boundary[1],
                        "gold_entity_type": gold_type,
                        "stage2_start": boundary[0] if stage2_type else None,
                        "stage2_end": boundary[1] if stage2_type else None,
                        "stage2_entity_type": stage2_type,
                        "stage4_entity_type": stage4_type,
                        "outcome": outcome,
                    }
                )

        for boundary, stage4_type in stage4_by_boundary.items():
            if boundary in gold_boundaries:
                continue
            counts["boundary_false_positive"] += 1
            counts["false_positive"] += 1
            detail_rows.append(
                {
                    "model_id": model_id,
                    "record_id": record_id,
                    "dataset_source": record["dataset_source"],
                    "text": record["text"],
                    "gold_start": None,
                    "gold_end": None,
                    "gold_entity_type": None,
                    "stage2_start": boundary[0],
                    "stage2_end": boundary[1],
                    "stage2_entity_type": stage2_by_boundary.get(boundary),
                    "stage4_entity_type": stage4_type,
                    "outcome": "false_positive_boundary",
                }
            )

        if not gold and stage4:
            counts["o_only_false_positive_records"] += 1
        if not gold:
            counts["o_only_records"] += 1

    counts["stage2_boundary_false_positive"] = counts["false_positive"]
    counts["stage2_boundary_errors_total"] = (
        counts["stage2_boundary_false_negative"]
        + counts["stage2_boundary_false_positive"]
    )
    counts["category_decisions_after_boundary_match"] = (
        counts["s3_rescued"]
        + counts["s3_regressed"]
        + counts["s3_still_wrong"]
        + counts["s3_unchanged_correct"]
    )
    return dict(counts), detail_rows


def evaluate_system(
    *,
    model_id: str,
    task_scope: str,
    dev_records: Sequence[Mapping[str, Any]],
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    duplicate_strata: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    metrics = evaluate_predictions(dev_records, predictions)
    summary = flatten_metrics_row(
        metrics,
        baseline_id=model_id,
        task_scope=task_scope,
        split="dev",
    )
    per_class = make_per_class_rows(
        metrics,
        baseline_id=model_id,
        task_scope=task_scope,
        split="dev",
    )
    partitions = prediction_partition_rows(
        dev_records,
        predictions,
        model_id=model_id,
        task_scope=task_scope,
        split="dev",
        threshold=0.0,
        bundle=None,
    )
    return metrics, summary, per_class, partitions


def write_markdown_summary(
    output_dir: Path,
    summary_rows: Sequence[Mapping[str, Any]],
    decomposition_rows: Sequence[Mapping[str, Any]],
    context_audit: Mapping[str, Any],
) -> None:
    lines = [
        "# Stage 4 RQ1-C Dev End-to-End Results",
        "",
        "Task scope: **two-stage end-to-end IPI Span detection**.",
        "",
        "Stage 2 predicts character boundaries and a provisional category. "
        "Stage 4 discards the provisional category, reconstructs the three-turn "
        "context, and applies the frozen S3 classifier to each predicted boundary.",
        "",
        "The sealed test split was not read.",
        "",
        "| System | Strict Span F1 | Boundary F1 | Typed Span Macro F1 | O-only FPR | Predicted Spans |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {baseline_id} | {strict_f1:.4f} | {boundary_f1:.4f} | "
            "{typed_span_macro_f1:.4f} | {o_only_record_false_positive_rate:.4f} | "
            "{predicted_spans} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Error decomposition",
            "",
            "| System | Boundary FN | Category Errors | S3 Rescued | S3 Regressed | S3 Still Wrong | Boundary FP |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in decomposition_rows:
        lines.append(
            "| {model_id} | {stage2_boundary_false_negative} | "
            "{stage2_category_error} | {s3_rescued} | {s3_regressed} | "
            "{s3_still_wrong} | {stage2_boundary_false_positive} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Context audit",
            "",
            f"- Dev Span context rows checked: {context_audit['existing_span_context_rows_checked']}",
            f"- Maximum Stage 4 MedBERT tokens: {context_audit['max_stage4_context_tokens']}",
            f"- Contexts above 512 tokens: {context_audit['over_512_contexts']}",
            f"- Predicted Spans with no tokenizer overlap: {context_audit['no_token_overlap_spans']}",
            "- Gold boundaries/types were not passed to S3.",
            "",
        ]
    )
    (output_dir / "stage4_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    """Run the Dev-only end-to-end evaluation without opening the sealed test set."""

    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    dev_records = load_jsonl(PROCESSED_DEV)
    dev_ids = {str(record["id"]) for record in dev_records}
    if len(dev_ids) != len(dev_records):
        raise ValueError("Duplicate Dev record IDs")
    raw_context, raw_context_audit = load_dev_turn_context(dev_records)
    reconstructed_context, reconstruction_audit = audit_dev_context_reconstruction(
        dev_records,
        raw_context,
    )
    duplicate_strata = load_duplicate_strata()

    stage2_root = args.stage2_root.resolve()
    model_ids = ("C2_bert_base_chinese_full", "C4_medbert_full_finetune")
    stage2_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    stage2_metadata: dict[str, dict[str, Any]] = {}
    for model_id in model_ids:
        predictions, metadata = load_stage2_predictions(
            model_id,
            dev_records,
            stage2_root,
        )
        stage2_predictions[model_id] = predictions
        stage2_metadata[model_id] = metadata

    classifier_path = args.stage3_classifier.resolve()
    if not classifier_path.exists():
        raise FileNotFoundError(classifier_path)
    classifier = joblib.load(classifier_path)
    if not hasattr(classifier, "classes_"):
        raise ValueError("Stage 3 classifier has no classes_ attribute")
    if [LABELS[int(value)] for value in classifier.classes_] != list(LABELS):
        raise ValueError("Stage 3 classifier class order does not match labels")

    stage4_predictions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    stage4_extraction: dict[str, dict[str, Any]] = {}
    stage4_span_details: list[dict[str, Any]] = []
    span_rows_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_id in model_ids:
        span_rows = build_stage4_span_rows(
            model_id,
            stage2_predictions[model_id],
            dev_records,
            reconstructed_context,
        )
        span_rows_by_model[model_id] = span_rows
        embeddings, extraction_metadata = extract_stage3_embeddings(
            span_rows,
            medbert_path=args.medbert_path.resolve(),
            batch_size=args.embedding_batch_size,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        stage4_predictions[model_id], details = classify_stage4(
            model_id,
            stage2_predictions[model_id],
            span_rows,
            embeddings,
            classifier,
        )
        stage4_extraction[model_id] = extraction_metadata
        stage4_span_details.extend(details)

    system_specs: list[tuple[str, str, Mapping[str, Sequence[Mapping[str, Any]]]]] = [
        (
            "C2_single_stage",
            "end_to_end_char_span_detection",
            stage2_predictions["C2_bert_base_chinese_full"],
        ),
        (
            "C4_single_stage",
            "end_to_end_char_span_detection",
            stage2_predictions["C4_medbert_full_finetune"],
        ),
        (
            "C2_boundary_S3_category",
            "two_stage_end_to_end_char_span_detection",
            stage4_predictions["C2_bert_base_chinese_full"],
        ),
        (
            "C4_boundary_S3_category",
            "two_stage_end_to_end_char_span_detection",
            stage4_predictions["C4_medbert_full_finetune"],
        ),
    ]

    summary_rows: list[dict[str, Any]] = []
    per_class_rows: list[dict[str, Any]] = []
    partition_rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []
    all_error_details: list[dict[str, Any]] = []
    system_results: dict[str, Any] = {}
    for model_id, task_scope, predictions in system_specs:
        metrics, summary, per_class, partitions = evaluate_system(
            model_id=model_id,
            task_scope=task_scope,
            dev_records=dev_records,
            predictions=predictions,
            duplicate_strata=duplicate_strata,
        )
        summary_rows.append(summary)
        per_class_rows.extend(per_class)
        partition_rows.extend(partitions)
        system_results[model_id] = {
            "task_scope": task_scope,
            "metrics": metrics,
            "summary": summary,
        }
        jsonl_write(
            output_dir / "predictions" / f"{model_id}_dev_predictions.jsonl",
            (
                {
                    "id": record["id"],
                    "text": record["text"],
                    "gold_spans": reference_span_dicts(record),
                    "predicted_spans": predictions[str(record["id"])],
                }
                for record in dev_records
            ),
        )
        if model_id in {
            "C2_boundary_S3_category",
            "C4_boundary_S3_category",
        }:
            base_model_id = (
                "C2_bert_base_chinese_full"
                if model_id.startswith("C2")
                else "C4_medbert_full_finetune"
            )
            decomposition, details = error_decomposition(
                model_id,
                dev_records,
                stage2_predictions[base_model_id],
                predictions,
            )
            decomposition_rows.append({"model_id": model_id, **decomposition})
            all_error_details.extend(details)

    write_csv(output_dir / "stage4_summary.csv", summary_rows)
    write_csv(output_dir / "stage4_per_class.csv", per_class_rows)
    write_csv(output_dir / "stage4_partitions.csv", partition_rows)
    write_csv(output_dir / "stage4_error_decomposition.csv", decomposition_rows)
    if all_error_details:
        write_csv(output_dir / "stage4_error_details.csv", all_error_details)
    write_csv(output_dir / "stage4_span_predictions.csv", stage4_span_details)

    max_stage4_tokens = max(
        int(metadata["max_encoded_tokens"])
        for metadata in stage4_extraction.values()
    )
    total_over_512 = sum(
        int(metadata["over_512_rows"])
        for metadata in stage4_extraction.values()
    )
    total_no_overlap = sum(
        int(metadata["no_token_overlap_rows"])
        for metadata in stage4_extraction.values()
    )
    context_audit = {
        **raw_context_audit,
        **reconstruction_audit,
        "offset_method": "explicit_target_sentence_start",
        "fragile_text_search_removed": True,
        "stage2_predicted_spans": {
            model_id: len(span_rows)
            for model_id, span_rows in span_rows_by_model.items()
        },
        "stage4_embedding_extraction": stage4_extraction,
        "max_stage4_context_tokens": max_stage4_tokens,
        "max_position_embeddings": int(
            next(iter(stage4_extraction.values()))["max_position_embeddings"]
        ),
        "over_512_contexts": total_over_512,
        "no_token_overlap_spans": total_no_overlap,
        "gold_boundary_or_type_passed_to_s3": False,
        "stage2_predicted_type_passed_to_s3": False,
        "test_opened": False,
    }
    json_write(output_dir / "stage4_context_audit.json", context_audit)

    complete = {
        "stage": "RQ1-C",
        "task_scope": "two_stage_end_to_end_ipi_span_detection",
        "split": "dev",
        "test_opened": False,
        "label_status": LABEL_STATUS,
        "human_gold": False,
        "systems": system_results,
        "stage2_inputs": stage2_metadata,
        "stage3_classifier": {
            "path": str(classifier_path),
            "sha256": sha256_file(classifier_path),
            "selected_parameters": read_json(
                STAGE3_ROOT / "S3_medbert_context_linear" / "metrics.json"
            )["selected_parameters"],
        },
        "context_audit": context_audit,
        "wall_clock_seconds": time.perf_counter() - started,
        "limitations": [
            "Single-annotator manually verified labels; human_gold is false.",
            "Dev is used for Stage 2 epoch/threshold selection and is also the "
            "reported evaluation split, so selection bias remains.",
            "S3 was selected on oracle-boundary Dev data; Stage 4 applies it to "
            "predicted boundaries without retuning.",
            "Only Dev is read; the sealed test split remains closed.",
        ],
    }
    json_write(output_dir / "stage4_complete.json", complete)
    write_markdown_summary(
        output_dir,
        summary_rows,
        decomposition_rows,
        context_audit,
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "systems": [row["baseline_id"] for row in summary_rows],
                "max_stage4_context_tokens": max_stage4_tokens,
                "test_opened": False,
                "wall_clock_seconds": complete["wall_clock_seconds"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
