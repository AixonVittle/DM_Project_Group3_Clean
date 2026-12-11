"""Shared character-span evaluation utilities.

The frozen evaluation unit is the original Unicode character span.  Model
predictions must therefore be represented as half-open character offsets
``[start, end)`` before metrics are computed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence


ENTITY_TYPES: tuple[str, ...] = (
    "AGE",
    "DURATION",
    "REL_TIME",
    "FAMILY",
    "OTHER_IPI",
)

BIO_LABELS: tuple[str, ...] = (
    "O",
    "B-AGE",
    "I-AGE",
    "B-DURATION",
    "I-DURATION",
    "B-REL_TIME",
    "I-REL_TIME",
    "B-FAMILY",
    "I-FAMILY",
    "B-OTHER_IPI",
    "I-OTHER_IPI",
)

BIO_LABEL_IDS: dict[str, int] = {
    label: index for index, label in enumerate(BIO_LABELS)
}

EVALUATION_CONTRACT: dict[str, Any] = {
    "evaluator_version": "char-span-eval-v1",
    "offset_unit": "unicode_character",
    "offset_convention": "half_open_[start,end)",
    "authoritative_boundary": "single_annotator_manually_verified_character_spans",
    "strict_typed_span_match": (
        "predicted start, end, and entity_type must all match the reference span"
    ),
    "boundary_only_match": (
        "predicted start and end must match a reference span; entity_type is ignored"
    ),
    "macro_f1": (
        "unweighted mean of strict typed span F1 over all five entity types; "
        "an undefined per-class F1 is counted as zero"
    ),
    "o_only_record_false_positive_rate": (
        "records whose reference spans are empty and that receive at least one "
        "predicted span, divided by all reference O-only records"
    ),
    "primary_metric": "strict_micro_f1",
}


@dataclass(frozen=True, order=True)
class Span:
    """One validated, half-open character span and its IPI category."""

    start: int
    end: int
    entity_type: str

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the span."""
        return {
            "start": self.start,
            "end": self.end,
            "entity_type": self.entity_type,
        }


def _require_int(value: Any, field: str) -> int:
    """Reject booleans and non-integers after JSON parsing."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    return value


def normalize_span(
    raw: Mapping[str, Any] | Span,
    *,
    text_length: int | None = None,
    context: str = "span",
) -> Span:
    """Validate and normalize one span without changing its boundary."""
    if isinstance(raw, Span):
        span = raw
    else:
        start = _require_int(raw.get("start"), f"{context}.start")
        end = _require_int(raw.get("end"), f"{context}.end")
        entity_type = raw.get("entity_type")
        if entity_type not in ENTITY_TYPES:
            raise ValueError(
                f"{context}.entity_type must be one of {ENTITY_TYPES}, "
                f"got {entity_type!r}"
            )
        span = Span(start=start, end=end, entity_type=entity_type)

    if span.entity_type not in ENTITY_TYPES:
        raise ValueError(
            f"{context}.entity_type must be one of {ENTITY_TYPES}, "
            f"got {span.entity_type!r}"
        )
    if span.start < 0 or span.end <= span.start:
        raise ValueError(
            f"{context} must satisfy 0 <= start < end, got "
            f"[{span.start}, {span.end})"
        )
    if text_length is not None and span.end > text_length:
        raise ValueError(
            f"{context} ends at {span.end}, beyond text length {text_length}"
        )
    return span


def normalize_spans(
    raw_spans: Iterable[Mapping[str, Any] | Span],
    *,
    text_length: int | None = None,
    context: str = "spans",
) -> list[Span]:
    """Validate a span collection and reject duplicate typed annotations."""
    spans = [
        normalize_span(
            raw,
            text_length=text_length,
            context=f"{context}[{index}]",
        )
        for index, raw in enumerate(raw_spans)
    ]
    keys = [(span.start, span.end, span.entity_type) for span in spans]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{context} contains duplicate typed spans")
    return spans


def bio_labels_to_spans(
    labels: Sequence[str],
    *,
    tokens: Sequence[str] | None = None,
    context: str = "BIO",
) -> list[Span]:
    """Decode character-level BIO labels into typed spans."""
    spans: list[Span] = []
    active_type: str | None = None
    active_start: int | None = None

    def close_active(end: int) -> None:
        nonlocal active_type, active_start
        if active_type is not None and active_start is not None:
            spans.append(
                Span(start=active_start, end=end, entity_type=active_type)
            )
        active_type = None
        active_start = None

    for index, label in enumerate(labels):
        if label not in BIO_LABEL_IDS:
            raise ValueError(f"{context}[{index}] has illegal BIO label {label!r}")
        if label == "O":
            close_active(index)
            continue

        prefix, entity_type = label.split("-", 1)
        if entity_type not in ENTITY_TYPES:
            raise ValueError(
                f"{context}[{index}] has unsupported entity type {entity_type!r}"
            )
        if prefix == "B":
            close_active(index)
            active_type = entity_type
            active_start = index
            continue

        if prefix != "I":
            raise ValueError(f"{context}[{index}] has illegal prefix {prefix!r}")
        if active_type != entity_type or active_start is None:
            raise ValueError(
                f"{context}[{index}] has orphan or type-mismatched I label "
                f"{label!r}"
            )

    close_active(len(labels))

    if tokens is not None and len(tokens) != len(labels):
        raise ValueError(
            f"{context} token/label length mismatch: {len(tokens)} != {len(labels)}"
        )
    return spans


def reference_spans(record: Mapping[str, Any]) -> list[Span]:
    """Read gold spans, falling back to character-level BIO labels."""
    text = record.get("text")
    if not isinstance(text, str):
        raise ValueError(f"record {record.get('id')!r} has no string text")
    raw_spans = record.get("spans")
    if raw_spans is None and "bio_labels" in record:
        return bio_labels_to_spans(
            record["bio_labels"],
            tokens=record.get("tokens"),
            context=f"record {record.get('id')!r} BIO",
        )
    if raw_spans is None:
        raise ValueError(f"record {record.get('id')!r} has neither spans nor BIO")
    return normalize_spans(
        raw_spans,
        text_length=len(text),
        context=f"record {record.get('id')!r} reference spans",
    )


def _safe_divide(numerator: int, denominator: int) -> float:
    """Use the project's zero-denominator convention for undefined ratios."""
    return numerator / denominator if denominator else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Compute precision, recall, F1 and the underlying count triple."""
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _match_counts(
    gold: Sequence[Span],
    predicted: Sequence[Span],
    *,
    typed: bool,
) -> tuple[int, int, int]:
    """Count record-local matches; callers must never pool offsets globally."""
    if typed:
        gold_keys = {(span.start, span.end, span.entity_type) for span in gold}
        pred_keys = {
            (span.start, span.end, span.entity_type) for span in predicted
        }
    else:
        gold_keys = {(span.start, span.end) for span in gold}
        pred_keys = {(span.start, span.end) for span in predicted}
    tp = len(gold_keys & pred_keys)
    fp = len(pred_keys - gold_keys)
    fn = len(gold_keys - pred_keys)
    return tp, fp, fn


def _assert_non_overlapping(spans: Sequence[Span], context: str) -> None:
    """Enforce the one-label-per-character assumption of the span contract."""
    ordered = sorted(spans, key=lambda span: (span.start, span.end))
    previous_end = -1
    for span in ordered:
        if span.start < previous_end:
            raise ValueError(f"{context} contains overlapping spans")
        previous_end = span.end


def evaluate_predictions(
    reference_records: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any] | Span]],
) -> dict[str, Any]:
    """Evaluate one prediction set with the frozen character-span contract."""
    if not reference_records:
        raise ValueError("reference_records must not be empty")

    reference_by_id: dict[str, list[Span]] = {}
    text_length_by_id: dict[str, int] = {}
    for record in reference_records:
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("every reference record must have a non-empty string id")
        if record_id in reference_by_id:
            raise ValueError(f"duplicate reference record id: {record_id}")
        text = record.get("text")
        if not isinstance(text, str):
            raise ValueError(f"reference record {record_id} has no string text")
        spans = reference_spans(record)
        _assert_non_overlapping(spans, f"reference record {record_id}")
        reference_by_id[record_id] = spans
        text_length_by_id[record_id] = len(text)

    prediction_ids = set(predictions_by_id)
    reference_ids = set(reference_by_id)
    if prediction_ids != reference_ids:
        missing = sorted(reference_ids - prediction_ids)
        extra = sorted(prediction_ids - reference_ids)
        raise ValueError(
            f"prediction id mismatch; missing={missing[:5]}, extra={extra[:5]}"
        )

    prediction_by_id: dict[str, list[Span]] = {}
    for record_id in sorted(reference_ids):
        spans = normalize_spans(
            predictions_by_id[record_id],
            text_length=text_length_by_id[record_id],
            context=f"prediction record {record_id}",
        )
        _assert_non_overlapping(spans, f"prediction record {record_id}")
        prediction_by_id[record_id] = spans

    gold_all = [span for spans in reference_by_id.values() for span in spans]
    pred_all = [span for spans in prediction_by_id.values() for span in spans]

    # Matching must be record-local. Two different records can legitimately
    # contain a span at the same character offsets; a global set would merge
    # those observations and under-count true positives.
    strict_totals = Counter(tp=0, fp=0, fn=0)
    boundary_totals = Counter(tp=0, fp=0, fn=0)
    per_class_totals = {
        entity_type: Counter(tp=0, fp=0, fn=0)
        for entity_type in ENTITY_TYPES
    }
    for record_id in reference_ids:
        gold = reference_by_id[record_id]
        predicted = prediction_by_id[record_id]
        strict_counts = _match_counts(gold, predicted, typed=True)
        boundary_counts = _match_counts(gold, predicted, typed=False)
        for index, key in enumerate(("tp", "fp", "fn")):
            strict_totals[key] += strict_counts[index]
            boundary_totals[key] += boundary_counts[index]

        for entity_type in ENTITY_TYPES:
            gold_type = [
                span for span in gold if span.entity_type == entity_type
            ]
            pred_type = [
                span
                for span in predicted
                if span.entity_type == entity_type
            ]
            type_counts = _match_counts(gold_type, pred_type, typed=True)
            for index, key in enumerate(("tp", "fp", "fn")):
                per_class_totals[entity_type][key] += type_counts[index]

    strict_tp = strict_totals["tp"]
    strict_fp = strict_totals["fp"]
    strict_fn = strict_totals["fn"]
    boundary_tp = boundary_totals["tp"]
    boundary_fp = boundary_totals["fp"]
    boundary_fn = boundary_totals["fn"]

    per_class: dict[str, dict[str, float | int]] = {}
    for entity_type in ENTITY_TYPES:
        values = per_class_totals[entity_type]
        per_class[entity_type] = _prf(values["tp"], values["fp"], values["fn"])

    macro_f1 = sum(float(per_class[label]["f1"]) for label in ENTITY_TYPES) / len(
        ENTITY_TYPES
    )
    present_types = [
        label
        for label in ENTITY_TYPES
        if int(per_class[label]["tp"])
        + int(per_class[label]["fn"])
        > 0
    ]
    macro_f1_present_types = (
        sum(float(per_class[label]["f1"]) for label in present_types)
        / len(present_types)
        if present_types
        else 0.0
    )

    o_only_records = 0
    o_only_fp_records = 0
    o_only_chars = 0
    o_only_predicted_positive_chars = 0
    boundary_correct_type_wrong = 0
    type_correct_boundary_wrong = 0

    for record_id in reference_ids:
        gold = reference_by_id[record_id]
        predicted = prediction_by_id[record_id]
        gold_boundaries = {(span.start, span.end) for span in gold}
        pred_boundaries = {(span.start, span.end) for span in predicted}
        gold_typed = {
            (span.start, span.end, span.entity_type) for span in gold
        }
        pred_typed = {
            (span.start, span.end, span.entity_type) for span in predicted
        }

        boundary_correct_type_wrong += len(gold_boundaries & pred_boundaries)
        boundary_correct_type_wrong -= len(gold_typed & pred_typed)
        type_correct_boundary_wrong += sum(
            1
            for gold_span in gold
            if not any(
                pred_span.entity_type == gold_span.entity_type
                and (pred_span.start, pred_span.end)
                == (gold_span.start, gold_span.end)
                for pred_span in predicted
            )
            and any(
                pred_span.entity_type == gold_span.entity_type
                for pred_span in predicted
            )
        )

        if not gold:
            o_only_records += 1
            o_only_chars += text_length_by_id[record_id]
            if predicted:
                o_only_fp_records += 1
                o_only_predicted_positive_chars += sum(
                    span.end - span.start for span in predicted
                )

    return {
        "evaluator_version": EVALUATION_CONTRACT["evaluator_version"],
        "records": len(reference_ids),
        "reference_spans": len(gold_all),
        "predicted_spans": len(pred_all),
        "reference_records_with_spans": sum(
            1 for spans in reference_by_id.values() if spans
        ),
        "reference_o_only_records": o_only_records,
        "strict_typed": {
            **_prf(strict_tp, strict_fp, strict_fn),
            "macro_f1": macro_f1,
            "macro_f1_present_types": macro_f1_present_types,
            "per_class": per_class,
        },
        "boundary_only": _prf(boundary_tp, boundary_fp, boundary_fn),
        "o_only": {
            "false_positive_records": o_only_fp_records,
            "record_false_positive_rate": _safe_divide(
                o_only_fp_records, o_only_records
            ),
            "reference_characters": o_only_chars,
            "predicted_positive_characters": o_only_predicted_positive_chars,
            "character_false_positive_rate": _safe_divide(
                o_only_predicted_positive_chars, o_only_chars
            ),
        },
        "error_analysis": {
            "boundary_correct_type_wrong": boundary_correct_type_wrong,
            "type_correct_boundary_wrong": type_correct_boundary_wrong,
        },
    }


def evaluate_by_partition(
    reference_records: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any] | Span]],
    partition_fn: Callable[[Mapping[str, Any]], str],
) -> dict[str, dict[str, Any]]:
    """Evaluate the same predictions on disjoint, named record partitions."""
    partitions: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in reference_records:
        partitions[partition_fn(record)].append(record)

    results: dict[str, dict[str, Any]] = {}
    for partition_name in sorted(partitions):
        records = partitions[partition_name]
        ids = {record["id"] for record in records}
        subset_predictions = {
            record_id: predictions_by_id[record_id] for record_id in ids
        }
        results[partition_name] = evaluate_predictions(
            records, subset_predictions
        )
    return results


def flatten_metrics_row(
    metrics: Mapping[str, Any],
    *,
    baseline_id: str,
    task_scope: str,
    split: str,
) -> dict[str, Any]:
    """Flatten nested evaluator output into one reproducible results-table row."""
    strict = metrics["strict_typed"]
    boundary = metrics["boundary_only"]
    o_only = metrics["o_only"]
    return {
        "baseline_id": baseline_id,
        "task_scope": task_scope,
        "split": split,
        "records": metrics["records"],
        "reference_spans": metrics["reference_spans"],
        "predicted_spans": metrics["predicted_spans"],
        "strict_tp": strict["tp"],
        "strict_fp": strict["fp"],
        "strict_fn": strict["fn"],
        "strict_precision": strict["precision"],
        "strict_recall": strict["recall"],
        "strict_f1": strict["f1"],
        "typed_span_macro_f1": strict["macro_f1"],
        "boundary_tp": boundary["tp"],
        "boundary_fp": boundary["fp"],
        "boundary_fn": boundary["fn"],
        "boundary_precision": boundary["precision"],
        "boundary_recall": boundary["recall"],
        "boundary_f1": boundary["f1"],
        "o_only_reference_records": metrics["reference_o_only_records"],
        "o_only_false_positive_records": o_only["false_positive_records"],
        "o_only_record_false_positive_rate": o_only[
            "record_false_positive_rate"
        ],
        "o_only_character_false_positive_rate": o_only[
            "character_false_positive_rate"
        ],
        "boundary_correct_type_wrong": metrics["error_analysis"][
            "boundary_correct_type_wrong"
        ],
        "type_correct_boundary_wrong": metrics["error_analysis"][
            "type_correct_boundary_wrong"
        ],
    }


def make_per_class_rows(
    metrics: Mapping[str, Any],
    *,
    baseline_id: str,
    task_scope: str,
    split: str,
) -> list[dict[str, Any]]:
    """Expand the five strict per-class records into CSV-ready rows."""
    rows: list[dict[str, Any]] = []
    for entity_type, values in metrics["strict_typed"]["per_class"].items():
        rows.append(
            {
                "baseline_id": baseline_id,
                "task_scope": task_scope,
                "split": split,
                "entity_type": entity_type,
                "tp": values["tp"],
                "fp": values["fp"],
                "fn": values["fn"],
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
            }
        )
    return rows


def class_confusion_rows(
    reference_records: Sequence[Mapping[str, Any]],
    predictions_by_id: Mapping[str, Sequence[Mapping[str, Any] | Span]],
) -> list[dict[str, Any]]:
    """Count strict-boundary category confusion for oracle-boundary analysis."""
    counts: Counter[tuple[str, str]] = Counter()
    for record in reference_records:
        record_id = record["id"]
        gold = reference_spans(record)
        predicted = normalize_spans(
            predictions_by_id[record_id],
            text_length=len(record["text"]),
            context=f"prediction record {record_id}",
        )
        predicted_by_boundary: dict[tuple[int, int], list[str]] = defaultdict(list)
        for span in predicted:
            predicted_by_boundary[(span.start, span.end)].append(span.entity_type)
        for gold_span in gold:
            types = predicted_by_boundary.get((gold_span.start, gold_span.end), [])
            for predicted_type in types:
                counts[(gold_span.entity_type, predicted_type)] += 1

    rows: list[dict[str, Any]] = []
    for gold_type in ENTITY_TYPES:
        for predicted_type in ENTITY_TYPES:
            rows.append(
                {
                    "reference_entity_type": gold_type,
                    "predicted_entity_type": predicted_type,
                    "count": counts[(gold_type, predicted_type)],
                }
            )
    return rows

