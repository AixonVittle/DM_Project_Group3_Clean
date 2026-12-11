"""Train the character n-gram plus CRF baseline for RQ1-A.

The script consumes frozen ``*_char_bio.jsonl`` records, trains only on the
training split, selects a confidence threshold on dev, and never reads test.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import joblib
import sklearn_crfsuite

from rq1_common import (
    BIO_LABELS,
    decode_probabilities_to_spans,
    evaluate_bundle,
    evaluate_overall,
    filter_predictions,
    json_write,
    jsonl_write,
    load_split,
    per_class_rows,
    prediction_partition_rows,
    reference_span_dicts,
    span_label_counts,
    summary_row,
)


def build_parser() -> argparse.ArgumentParser:
    """Define the reproducible command-line interface for the CRF baseline."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--c1", type=float, default=0.1)
    parser.add_argument("--c2", type=float, default=0.1)
    parser.add_argument("--max-iterations", type=int, default=120)
    parser.add_argument(
        "--max-train-records",
        type=int,
        default=0,
        help="Optional smoke-test limit; 0 uses the complete training split.",
    )
    parser.add_argument(
        "--max-dev-records",
        type=int,
        default=0,
        help="Optional smoke-test limit; 0 uses the complete dev split.",
    )
    return parser


def char_features(text: str, index: int) -> dict[str, Any]:
    """Return local character n-gram features for one character position."""
    character = text[index]
    previous = text[index - 1] if index > 0 else "<BOS>"
    following = text[index + 1] if index + 1 < len(text) else "<EOS>"
    previous2 = text[index - 2] if index > 1 else "<BOS2>"
    following2 = text[index + 2] if index + 2 < len(text) else "<EOS2>"
    return {
        "bias": 1.0,
        "char": character,
        "char.lower": character.lower(),
        "prev": previous,
        "next": following,
        "prev2": previous2,
        "next2": following2,
        "bigram_prev": previous + character,
        "bigram_next": character + following,
        "trigram": previous + character + following,
        "position": "start" if index == 0 else "end" if index + 1 == len(text) else "middle",
    }


def sent2features(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert one character-BIO record into a sequence of CRF features."""
    text = str(record["text"])
    return [char_features(text, index) for index in range(len(text))]


def sent2labels(record: dict[str, Any]) -> list[str]:
    """Return the character-level BIO labels in sequence order."""
    return list(record["bio_labels"])


def predict_with_marginals(
    crf: sklearn_crfsuite.CRF,
    records: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Predict character marginals and decode them into offset-based spans.

    CRF marginals are used instead of only the Viterbi labels so confidence
    filtering remains comparable with the transformer models.
    """
    features = [sent2features(record) for record in records]
    marginals = crf.predict_marginals(features)
    predictions: dict[str, list[dict[str, Any]]] = {}
    for record, row_marginals in zip(records, marginals):
        probabilities = [
            [
                float(label_marginals.get(label, 0.0))
                for label in BIO_LABELS
            ]
            for label_marginals in row_marginals
        ]
        offsets = [(index, index + 1) for index in range(len(record["text"]))]
        spans = decode_probabilities_to_spans(
            probabilities, offsets, text=str(record["text"])
        )
        predictions[str(record["id"])] = spans
    return predictions


def threshold_search(
    records: Sequence[dict[str, Any]],
    raw_predictions: dict[str, list[dict[str, Any]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select the dev threshold using strict F1 with a Macro-F1 tie-breaker."""
    best: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    for threshold in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        filtered = filter_predictions(raw_predictions, threshold)
        overall = evaluate_overall(records, filtered)
        strict = overall["strict_typed"]
        score = 0.7 * float(strict["f1"]) + 0.3 * float(strict["macro_f1"])
        rows.append(
            {
                "threshold": threshold,
                "strict_f1": float(strict["f1"]),
                "macro_f1": float(strict["macro_f1"]),
                "boundary_f1": float(overall["boundary_only"]["f1"]),
                "selection_score": score,
            }
        )
        if best is None or score > best["selection_score"]:
            best = {
                "threshold": threshold,
                "selection_score": score,
                "predictions": filtered,
            }
    assert best is not None
    return best, rows


def main() -> None:
    """Train, select, evaluate on dev, and persist the CRF baseline artifacts."""
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_records = load_split("train")
    dev_records = load_split("dev")
    if args.max_train_records > 0:
        train_records = train_records[: args.max_train_records]
    if args.max_dev_records > 0:
        dev_records = dev_records[: args.max_dev_records]
    started = time.perf_counter()
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs",
        c1=args.c1,
        c2=args.c2,
        max_iterations=args.max_iterations,
        all_possible_transitions=True,
        verbose=True,
    )
    crf.fit(
        [sent2features(record) for record in train_records],
        [sent2labels(record) for record in train_records],
    )
    training_seconds = time.perf_counter() - started
    raw_predictions = predict_with_marginals(crf, dev_records)
    selected, threshold_rows = threshold_search(dev_records, raw_predictions)
    predictions = selected["predictions"]
    bundle = evaluate_bundle(dev_records, predictions)
    joblib.dump(crf, output_dir / "char_crf_model.joblib")
    result = {
        "status": "completed",
        "stage": "RQ1-A",
        "split": "dev",
        "test_opened": False,
        "model_id": "C1_char_1_3gram_crf",
        "model_type": "character 1-3 gram features + CRF",
        "training_parameters": {
            "algorithm": "lbfgs",
            "c1": args.c1,
            "c2": args.c2,
            "max_iterations": args.max_iterations,
            "all_possible_transitions": True,
        },
        "train_records": len(train_records),
        "dev_records": len(dev_records),
        "train_span_counts": span_label_counts(train_records),
        "dev_span_counts": span_label_counts(dev_records),
        "best_threshold": selected["threshold"],
        "best_dev_selection_score": selected["selection_score"],
        "threshold_search": threshold_rows,
        "dev_bundle": bundle,
        "dev_summary": summary_row(
            bundle,
            model_id="C1_char_1_3gram_crf",
            task_scope="end_to_end_char_span_detection",
            split="dev",
            threshold=selected["threshold"],
        ),
        "dev_per_class": per_class_rows(
            bundle,
            model_id="C1_char_1_3gram_crf",
            task_scope="end_to_end_char_span_detection",
            split="dev",
        ),
        "dev_partitions": prediction_partition_rows(
            dev_records,
            predictions,
            model_id="C1_char_1_3gram_crf",
            task_scope="end_to_end_char_span_detection",
            split="dev",
            threshold=selected["threshold"],
            bundle=bundle,
        ),
        "training_seconds": training_seconds,
        "label_status": "single_annotator_manually_verified_labels",
        "human_gold": False,
        "scope": "Train on train, select threshold on dev. Sealed test is not read.",
    }
    json_write(output_dir / "metrics.json", result)
    jsonl_write(
        output_dir / "dev_predictions.jsonl",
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
    print(
        json.dumps(
            {
                "model_id": result["model_id"],
                "status": "completed",
                "best_threshold": selected["threshold"],
                "strict_f1": bundle["overall"]["strict_typed"]["f1"],
                "macro_f1": bundle["overall"]["strict_typed"]["macro_f1"],
                "boundary_f1": bundle["overall"]["boundary_only"]["f1"],
                "training_seconds": training_seconds,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
