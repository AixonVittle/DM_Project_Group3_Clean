"""Run RQ1-B oracle-boundary five-class IPI classification.

The human-reviewed Span boundaries are held fixed. Only the entity category is
predicted, so this experiment must not be presented as end-to-end Span
detection. The sealed test split is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

from rq1_common import ENTITY_TYPES, PROJECT_ROOT, json_write, jsonl_write, load_jsonl


CONTEXT_ROOT = PROJECT_ROOT / "05_experiments" / "derived_context"
RESULTS_ROOT = PROJECT_ROOT / "05_experiments" / "rq1_results"
LABELS = tuple(ENTITY_TYPES)
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
LABEL_STATUS = "single_annotator_manually_verified_labels"
SELECTION_SCORE_DESCRIPTION = "0.7 * macro_f1 + 0.3 * accuracy"


def build_parser() -> argparse.ArgumentParser:
    """Define the oracle-boundary classification CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--medbert-path",
        type=Path,
        default=PROJECT_ROOT / "external_models" / "medbert-base-wwm-chinese",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite an existing result directory without deleting unrelated files.",
    )
    return parser


def set_seed(seed: int) -> None:
    """Seed all libraries used by the Stage 3 experiment."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def speaker_and_text(turn: Any) -> tuple[str, str]:
    """Extract a tolerant ``(speaker, text)`` pair from an optional turn."""
    if not isinstance(turn, dict):
        return "", ""
    return str(turn.get("speaker", "")), str(turn.get("text", ""))


def build_context_view(row: dict[str, Any]) -> dict[str, Any]:
    """Build one offset-preserving context view shared by every classifier."""
    target_sentence = str(row["target_sentence"])
    span_start = int(row["span_start"])
    span_end = int(row["span_end"])
    span_text = str(row["span_text"])
    if not (0 <= span_start < span_end <= len(target_sentence)):
        raise ValueError(f"{row.get('span_id')}: invalid target Span offsets")
    if target_sentence[span_start:span_end] != span_text:
        raise ValueError(
            f"{row.get('span_id')}: target_sentence offsets do not reproduce span_text"
        )

    previous_speaker, previous_text = speaker_and_text(row.get("previous_turn"))
    next_speaker, next_text = speaker_and_text(row.get("next_turn"))
    pieces: list[str] = []
    if previous_text:
        pieces.append(f"[PREV:{previous_speaker}] {previous_text}")
    target_prefix = "[TARGET] "
    target_sentence_start = sum(len(piece) + 1 for piece in pieces) + len(
        target_prefix
    )
    pieces.append(target_prefix + target_sentence)
    if next_text:
        pieces.append(f"[NEXT:{next_speaker}] {next_text}")
    context_text = "\n".join(pieces)
    context_target_start = target_sentence_start + span_start
    context_target_end = target_sentence_start + span_end
    if context_text[context_target_start:context_target_end] != span_text:
        raise AssertionError(f"{row.get('span_id')}: context offsets are not stable")
    return {
        "span_id": str(row["span_id"]),
        "record_id": str(row["record_id"]),
        "dataset_source": str(row["dataset_source"]),
        "label": str(row["entity_type"]),
        "span_text": span_text,
        "target_sentence": target_sentence,
        "context_text": context_text,
        "target_sentence_start": target_sentence_start,
        "context_target_start": context_target_start,
        "context_target_end": context_target_end,
        "target_length": len(target_sentence),
        "span_length": len(span_text),
    }


def load_and_audit_split(split: str) -> list[dict[str, Any]]:
    """Load Stage 3 contexts and verify IDs, labels, and span offsets."""
    path = CONTEXT_ROOT / f"{split}_span_context.jsonl"
    raw_rows = load_jsonl(path)
    rows = [build_context_view(row) for row in raw_rows]
    ids = [row["span_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split}: duplicate span_id values")
    labels = Counter(row["label"] for row in rows)
    if set(labels) != set(LABELS):
        raise ValueError(f"{split}: label set mismatch: {sorted(labels)}")
    if any(row["label"] not in LABEL_TO_ID for row in rows):
        raise ValueError(f"{split}: unsupported label")
    return rows


def assert_train_dev_disjoint(
    train_rows: Sequence[dict[str, Any]], dev_rows: Sequence[dict[str, Any]]
) -> None:
    """Reject record- or span-level leakage between train and dev."""
    train_ids = {row["span_id"] for row in train_rows}
    dev_ids = {row["span_id"] for row in dev_rows}
    if train_ids & dev_ids:
        raise ValueError("train/dev span_id overlap")
    train_records = {row["record_id"] for row in train_rows}
    dev_records = {row["record_id"] for row in dev_rows}
    if train_records & dev_records:
        raise ValueError("train/dev record_id overlap")


def labels_array(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    """Encode Stage 3 labels as contiguous integer class IDs."""
    return np.asarray([LABEL_TO_ID[row["label"]] for row in rows], dtype=np.int64)


def selection_score(accuracy: float, macro_f1: float) -> float:
    """Return the frozen Stage 3 model-selection objective."""
    return 0.7 * macro_f1 + 0.3 * accuracy


def basic_metrics(gold: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    """Compute accuracy, Macro-F1, weighted F1, and per-class metrics."""
    label_ids = list(range(len(LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        gold,
        predicted,
        labels=label_ids,
        average=None,
        zero_division=0,
    )
    return {
        "records": int(len(gold)),
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_precision": float(
            precision_recall_fscore_support(
                gold, predicted, labels=label_ids, average="macro", zero_division=0
            )[0]
        ),
        "macro_recall": float(
            precision_recall_fscore_support(
                gold, predicted, labels=label_ids, average="macro", zero_division=0
            )[1]
        ),
        "macro_f1": float(
            f1_score(
                gold,
                predicted,
                labels=label_ids,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                gold,
                predicted,
                labels=label_ids,
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
    }


def bootstrap_ci(
    gold: np.ndarray,
    predicted: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Estimate percentile confidence intervals by resampling candidates."""
    if replicates <= 0:
        return {}
    rng = np.random.default_rng(seed)
    label_ids = list(range(len(LABELS)))
    accuracy_values: list[float] = []
    macro_values: list[float] = []
    n = len(gold)
    for _ in range(replicates):
        indices = rng.integers(0, n, size=n)
        sampled_gold = gold[indices]
        sampled_predicted = predicted[indices]
        accuracy_values.append(float(accuracy_score(sampled_gold, sampled_predicted)))
        macro_values.append(
            float(
                f1_score(
                    sampled_gold,
                    sampled_predicted,
                    labels=label_ids,
                    average="macro",
                    zero_division=0,
                )
            )
        )
    return {
        "accuracy": {
            "lower_95": float(np.quantile(accuracy_values, 0.025)),
            "upper_95": float(np.quantile(accuracy_values, 0.975)),
        },
        "macro_f1": {
            "lower_95": float(np.quantile(macro_values, 0.025)),
            "upper_95": float(np.quantile(macro_values, 0.975)),
        },
        "replicates": int(replicates),
        "method": "nonparametric row bootstrap over fixed dev predictions",
    }


def tune_predictor(
    rows: Sequence[dict[str, Any]],
    x_train: Any,
    y_train: np.ndarray,
    x_dev: Any,
    y_dev: np.ndarray,
    *,
    grid: Iterable[dict[str, Any]],
    factory: Callable[..., Any],
    bootstrap_replicates: int,
    seed: int,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    best_predictor: Any | None = None
    best_metrics: dict[str, Any] | None = None
    best_params: dict[str, Any] | None = None
    trials: list[dict[str, Any]] = []
    for params in grid:
        started = time.perf_counter()
        predictor = factory(**params)
        predictor.fit(x_train, y_train)
        predicted = np.asarray(predictor.predict(x_dev), dtype=np.int64)
        metrics = basic_metrics(y_dev, predicted)
        score = selection_score(metrics["accuracy"], metrics["macro_f1"])
        trial = {
            **params,
            "selection_score": score,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "fit_and_predict_seconds": time.perf_counter() - started,
        }
        trials.append(trial)
        if best_metrics is None or score > float(best_metrics["selection_score"]):
            best_predictor = predictor
            best_params = dict(params)
            best_metrics = {
                **metrics,
                "selection_score": score,
                "selected_parameters": dict(params),
            }
    if best_predictor is None or best_metrics is None or best_params is None:
        raise ValueError("Empty hyperparameter grid")
    predicted = np.asarray(best_predictor.predict(x_dev), dtype=np.int64)
    best_metrics["bootstrap_ci"] = bootstrap_ci(
        y_dev,
        predicted,
        replicates=bootstrap_replicates,
        seed=seed,
    )
    return best_predictor, best_metrics, trials


def metrics_rows(model_id: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "model_id": model_id,
            "label": label,
            **metrics["per_class"][label],
        }
        for label in LABELS
    ]


def confusion_rows(model_id: str, gold: np.ndarray, predicted: np.ndarray) -> list[dict[str, Any]]:
    matrix = confusion_matrix(gold, predicted, labels=list(range(len(LABELS))))
    return [
        {
            "model_id": model_id,
            "gold_label": gold_label,
            "predicted_label": predicted_label,
            "count": int(matrix[gold_index, predicted_index]),
        }
        for gold_index, gold_label in enumerate(LABELS)
        for predicted_index, predicted_label in enumerate(LABELS)
    ]


def length_bucket(length: int) -> str:
    if length <= 8:
        return "01_short_1_8"
    if length <= 16:
        return "02_medium_9_16"
    if length <= 32:
        return "03_long_17_32"
    return "04_very_long_33_plus"


def span_length_bucket(length: int) -> str:
    if length <= 2:
        return "01_span_1_2"
    if length <= 4:
        return "02_span_3_4"
    if length <= 8:
        return "03_span_5_8"
    return "04_span_9_plus"


def partition_rows(
    model_id: str,
    rows: Sequence[dict[str, Any]],
    gold: np.ndarray,
    predicted: np.ndarray,
) -> list[dict[str, Any]]:
    dimensions: dict[str, list[str]] = {
        "dataset_source": [row["dataset_source"] for row in rows],
        "target_length_bucket": [length_bucket(row["target_length"]) for row in rows],
        "span_length_bucket": [span_length_bucket(row["span_length"]) for row in rows],
    }
    output: list[dict[str, Any]] = []
    for dimension, values in dimensions.items():
        for value in sorted(set(values)):
            indices = np.asarray(
                [index for index, item in enumerate(values) if item == value],
                dtype=np.int64,
            )
            metrics = basic_metrics(gold[indices], predicted[indices])
            output.append(
                {
                    "model_id": model_id,
                    "partition_dimension": dimension,
                    "partition_value": value,
                    "records": metrics["records"],
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                }
            )
    return output


def prediction_rows(
    model_id: str,
    rows: Sequence[dict[str, Any]],
    gold: np.ndarray,
    predicted: np.ndarray,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        output.append(
            {
                "model_id": model_id,
                "span_id": row["span_id"],
                "record_id": row["record_id"],
                "dataset_source": row["dataset_source"],
                "span_text": row["span_text"],
                "true_label": LABELS[int(gold[index])],
                "predicted_label": LABELS[int(predicted[index])],
                "correct": bool(gold[index] == predicted[index]),
            }
        )
    return output


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_model_result(
    *,
    output_dir: Path,
    model_id: str,
    model_type: str,
    model_family: str,
    training_parameters: dict[str, Any],
    selection_trials: list[dict[str, Any]],
    dev_metrics: dict[str, Any],
    dev_rows: Sequence[dict[str, Any]],
    dev_gold: np.ndarray,
    predicted: np.ndarray,
    training_seconds: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "completed",
        "stage": "RQ1-B",
        "task_scope": "oracle_boundary_five_class_ipi_classification",
        "split": "dev",
        "test_opened": False,
        "model_id": model_id,
        "model_type": model_type,
        "model_family": model_family,
        "reference_boundary_source": LABEL_STATUS,
        "label_status": LABEL_STATUS,
        "human_gold": False,
        "labels": list(LABELS),
        "selection_metric": SELECTION_SCORE_DESCRIPTION,
        "selected_parameters": dev_metrics["selected_parameters"],
        "selection_trials": selection_trials,
        "dev_metrics": {
            key: value for key, value in dev_metrics.items() if key != "per_class"
        },
        "dev_per_class": metrics_rows(model_id, dev_metrics),
        "training_parameters": training_parameters,
        "training_seconds": training_seconds,
        "scope_note": (
            "Reviewed Span boundaries are fixed. O is absent because every row is "
            "a confirmed positive IPI Span. This does not evaluate boundary detection."
        ),
        **(extra or {}),
    }
    json_write(output_dir / "metrics.json", result)
    jsonl_write(
        output_dir / "dev_predictions.jsonl",
        prediction_rows(model_id, dev_rows, dev_gold, predicted),
    )
    write_csv(
        output_dir / "per_class.csv",
        metrics_rows(model_id, dev_metrics),
    )
    write_csv(
        output_dir / "confusion_matrix.csv",
        confusion_rows(model_id, dev_gold, predicted),
    )
    write_csv(
        output_dir / "partitions.csv",
        partition_rows(model_id, dev_rows, dev_gold, predicted),
    )
    return result


def run_tfidf_models(
    train_rows: Sequence[dict[str, Any]],
    dev_rows: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    seed: int,
    bootstrap_replicates: int,
) -> list[dict[str, Any]]:
    y_train = labels_array(train_rows)
    y_dev = labels_array(dev_rows)
    train_text = [row["context_text"] for row in train_rows]
    dev_text = [row["context_text"] for row in dev_rows]
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    x_train = vectorizer.fit_transform(train_text)
    x_dev = vectorizer.transform(dev_text)
    vectorization_seconds = time.perf_counter() - started

    parameter_grid = [
        {"C": c, "class_weight": class_weight}
        for c in (0.1, 0.5, 1.0, 2.0, 5.0)
        for class_weight in (None, "balanced")
    ]
    results: list[dict[str, Any]] = []

    lr_started = time.perf_counter()
    lr, lr_metrics, lr_trials = tune_predictor(
        dev_rows,
        x_train,
        y_train,
        x_dev,
        y_dev,
        grid=parameter_grid,
        factory=lambda **params: LogisticRegression(
            **params,
            solver="lbfgs",
            max_iter=3000,
            random_state=seed,
        ),
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    lr_seconds = time.perf_counter() - lr_started
    lr_predicted = np.asarray(lr.predict(x_dev), dtype=np.int64)
    lr_dir = output_dir / "S1_tfidf_char_1_3_lr"
    lr_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, lr_dir / "tfidf_vectorizer.joblib")
    joblib.dump(lr, lr_dir / "classifier.joblib")
    results.append(
        write_model_result(
            output_dir=lr_dir,
            model_id="S1_tfidf_char_1_3_lr",
            model_type="TF-IDF character 1-3 gram + Logistic Regression",
            model_family="traditional_sparse_text_classifier",
            training_parameters={
                "vectorizer": {
                    "analyzer": "char",
                    "ngram_range": [1, 3],
                    "min_df": 2,
                    "max_features": 150000,
                    "sublinear_tf": True,
                },
                "feature_count": int(x_train.shape[1]),
                "vectorization_seconds": vectorization_seconds,
            },
            selection_trials=lr_trials,
            dev_metrics=lr_metrics,
            dev_rows=dev_rows,
            dev_gold=y_dev,
            predicted=lr_predicted,
            training_seconds=lr_seconds,
        )
    )

    svm_started = time.perf_counter()
    svm, svm_metrics, svm_trials = tune_predictor(
        dev_rows,
        x_train,
        y_train,
        x_dev,
        y_dev,
        grid=parameter_grid,
        factory=lambda **params: LinearSVC(
            **params,
            dual="auto",
            max_iter=10_000,
            random_state=seed,
        ),
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    svm_seconds = time.perf_counter() - svm_started
    svm_predicted = np.asarray(svm.predict(x_dev), dtype=np.int64)
    svm_dir = output_dir / "S2_tfidf_char_1_3_linear_svm"
    svm_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, svm_dir / "tfidf_vectorizer.joblib")
    joblib.dump(svm, svm_dir / "classifier.joblib")
    results.append(
        write_model_result(
            output_dir=svm_dir,
            model_id="S2_tfidf_char_1_3_linear_svm",
            model_type="TF-IDF character 1-3 gram + Linear SVM",
            model_family="traditional_sparse_text_classifier",
            training_parameters={
                "vectorizer": {
                    "analyzer": "char",
                    "ngram_range": [1, 3],
                    "min_df": 2,
                    "max_features": 150000,
                    "sublinear_tf": True,
                },
                "feature_count": int(x_train.shape[1]),
                "vectorization_seconds": vectorization_seconds,
            },
            selection_trials=svm_trials,
            dev_metrics=svm_metrics,
            dev_rows=dev_rows,
            dev_gold=y_dev,
            predicted=svm_predicted,
            training_seconds=svm_seconds,
        )
    )
    return results


def target_token_mask(
    offsets: Sequence[tuple[int, int]],
    target_start: int,
    target_end: int,
) -> torch.Tensor:
    mask = torch.tensor(
        [
            token_start < target_end and token_end > target_start
            for token_start, token_end in offsets
        ],
        dtype=torch.bool,
    )
    if not bool(mask.any()):
        raise ValueError(
            f"No tokenizer token overlaps target Span [{target_start}, {target_end})"
        )
    return mask


def extract_medbert_embeddings(
    rows: Sequence[dict[str, Any]],
    *,
    model_path: Path,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()
    embeddings: list[np.ndarray] = []
    max_tokens = 0
    started = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [row["context_text"] for row in batch],
            padding=True,
            truncation=False,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
        offsets_batch = encoded.pop("offset_mapping")
        sequence_length = int(encoded["input_ids"].shape[1])
        max_tokens = max(max_tokens, sequence_length)
        if sequence_length > int(model.config.max_position_embeddings):
            raise ValueError(
                f"Context requires {sequence_length} tokens, above MedBERT limit "
                f"{model.config.max_position_embeddings}; silent truncation is forbidden"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state.float()
        batch_vectors: list[np.ndarray] = []
        for row_index, row in enumerate(batch):
            offsets = [tuple(map(int, pair)) for pair in offsets_batch[row_index].tolist()]
            mask = target_token_mask(
                offsets,
                int(row["context_target_start"]),
                int(row["context_target_end"]),
            ).to(device)
            pooled = hidden[row_index][mask].mean(dim=0)
            batch_vectors.append(pooled.cpu().numpy().astype(np.float32))
        embeddings.extend(batch_vectors)
    matrix = np.stack(embeddings)
    metadata = {
        "model_path": str(model_path.resolve()),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "device": device,
        "embedding_dimension": int(matrix.shape[1]),
        "max_encoded_tokens": int(max_tokens),
        "pooling": "mean of final-layer token states overlapping the fixed target Span",
        "encoder_frozen": True,
        "extraction_seconds": time.perf_counter() - started,
    }
    return matrix, metadata


def run_medbert_model(
    train_rows: Sequence[dict[str, Any]],
    dev_rows: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    model_path: Path,
    batch_size: int,
    seed: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    y_train = labels_array(train_rows)
    y_dev = labels_array(dev_rows)
    x_train, extraction_metadata = extract_medbert_embeddings(
        train_rows,
        model_path=model_path,
        batch_size=batch_size,
        device=device,
    )
    x_dev, dev_extraction_metadata = extract_medbert_embeddings(
        dev_rows,
        model_path=model_path,
        batch_size=batch_size,
        device=device,
    )
    if x_train.shape[1] != x_dev.shape[1]:
        raise ValueError("Train/dev MedBERT embedding dimensions differ")

    parameter_grid = [
        {"classifier__C": c, "classifier__class_weight": class_weight}
        for c in (0.01, 0.1, 1.0, 10.0)
        for class_weight in (None, "balanced")
    ]
    started = time.perf_counter()
    predictor, metrics, trials = tune_predictor(
        dev_rows,
        x_train,
        y_train,
        x_dev,
        y_dev,
        grid=parameter_grid,
        factory=lambda **params: Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        solver="lbfgs",
                        max_iter=3000,
                        random_state=seed,
                    ),
                ),
            ]
        ).set_params(**params),
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    classifier_seconds = time.perf_counter() - started
    predicted = np.asarray(predictor.predict(x_dev), dtype=np.int64)
    model_output_dir = output_dir / "S3_medbert_context_linear"
    model_output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        model_output_dir / "context_embeddings.npz",
        train=x_train,
        dev=x_dev,
    )
    joblib.dump(predictor, model_output_dir / "classifier.joblib")
    return write_model_result(
        output_dir=model_output_dir,
        model_id="S3_medbert_context_linear",
        model_type="Frozen MedBERT contextual Span representation + Logistic Regression",
        model_family="contextual_representation_learning",
        training_parameters={
            "representation": extraction_metadata,
            "dev_representation": dev_extraction_metadata,
            "classifier": {
                "scaler": "StandardScaler",
                "model": "LogisticRegression",
                "solver": "lbfgs",
                "max_iter": 3000,
            },
        },
        selection_trials=trials,
        dev_metrics=metrics,
        dev_rows=dev_rows,
        dev_gold=y_dev,
        predicted=predicted,
        training_seconds=(
            classifier_seconds
            + float(extraction_metadata["extraction_seconds"])
            + float(dev_extraction_metadata["extraction_seconds"])
        ),
    )


def write_stage3_summary(output_dir: Path, results: Sequence[dict[str, Any]]) -> None:
    summary_rows = [
        {
            "model_id": result["model_id"],
            "model_type": result["model_type"],
            "task_scope": result["task_scope"],
            "split": result["split"],
            "selected_parameters": json.dumps(
                result["selected_parameters"], ensure_ascii=False, sort_keys=True
            ),
            "records": result["dev_metrics"]["records"],
            "accuracy": result["dev_metrics"]["accuracy"],
            "macro_precision": result["dev_metrics"]["macro_precision"],
            "macro_recall": result["dev_metrics"]["macro_recall"],
            "macro_f1": result["dev_metrics"]["macro_f1"],
            "weighted_f1": result["dev_metrics"]["weighted_f1"],
            "selection_score": result["dev_metrics"]["selection_score"],
            "accuracy_ci_lower_95": result["dev_metrics"]["bootstrap_ci"]["accuracy"][
                "lower_95"
            ],
            "accuracy_ci_upper_95": result["dev_metrics"]["bootstrap_ci"]["accuracy"][
                "upper_95"
            ],
            "macro_f1_ci_lower_95": result["dev_metrics"]["bootstrap_ci"]["macro_f1"][
                "lower_95"
            ],
            "macro_f1_ci_upper_95": result["dev_metrics"]["bootstrap_ci"]["macro_f1"][
                "upper_95"
            ],
            "training_seconds": result["training_seconds"],
            "label_status": result["label_status"],
            "human_gold": result["human_gold"],
            "test_opened": result["test_opened"],
        }
        for result in results
    ]
    summary_rows.sort(key=lambda row: str(row["model_id"]))
    write_csv(output_dir / "stage3_summary.csv", summary_rows)

    per_class_rows: list[dict[str, Any]] = []
    partition_rows_all: list[dict[str, Any]] = []
    confusion_rows_all: list[dict[str, Any]] = []
    for result in results:
        model_id = str(result["model_id"])
        per_class_rows.extend(result["dev_per_class"])
        model_dir = next(
            path.parent
            for path in output_dir.glob("*/metrics.json")
            if json.loads(path.read_text(encoding="utf-8"))["model_id"] == model_id
        )
        with (model_dir / "partitions.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            partition_rows_all.extend(list(csv.DictReader(handle)))
        with (model_dir / "confusion_matrix.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            confusion_rows_all.extend(list(csv.DictReader(handle)))

    write_csv(output_dir / "stage3_per_class.csv", per_class_rows)
    write_csv(output_dir / "stage3_partitions.csv", partition_rows_all)
    write_csv(output_dir / "stage3_confusion_matrix.csv", confusion_rows_all)

    lines = [
        "# Stage 3 RQ1-B Dev Results",
        "",
        "Task scope: **oracle-boundary five-class IPI classification**.",
        "",
        "Reviewed Span boundaries are fixed; this experiment does not test boundary detection.",
        "",
        "The sealed test split was not read.",
        "",
        "| Model | Accuracy | Macro F1 | Weighted F1 | Accuracy 95% CI | Macro F1 95% CI | Selected parameters |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            "| {model_id} | {accuracy:.4f} | {macro_f1:.4f} | {weighted_f1:.4f} | "
            "[{accuracy_ci_lower_95:.4f}, {accuracy_ci_upper_95:.4f}] | "
            "[{macro_f1_ci_lower_95:.4f}, {macro_f1_ci_upper_95:.4f}] | `{selected_parameters}` |".format(
                **row
            )
        )
    (output_dir / "stage3_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    train_rows = load_and_audit_split("train")
    dev_rows = load_and_audit_split("dev")
    assert_train_dev_disjoint(train_rows, dev_rows)

    context_audit = {
        "artifact": "rq1-b-fixed-boundary-context-audit",
        "task_scope": "oracle_boundary_five_class_ipi_classification",
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "train_label_counts": dict(Counter(row["label"] for row in train_rows)),
        "dev_label_counts": dict(Counter(row["label"] for row in dev_rows)),
        "target_offsets_reproduce_span_text": True,
        "context_offsets_reproduce_span_text": True,
        "train_dev_span_id_overlap": 0,
        "train_dev_record_id_overlap": 0,
        "context_view": "[PREV:speaker] previous turn + [TARGET] target sentence + [NEXT:speaker] next turn",
        "label_usage": "target only; entity_type is never an input feature",
        "test_opened": False,
        "train_sha256": sha256_file(CONTEXT_ROOT / "train_span_context.jsonl"),
        "dev_sha256": sha256_file(CONTEXT_ROOT / "dev_span_context.jsonl"),
    }
    json_write(output_dir / "context_audit.json", context_audit)

    started = time.perf_counter()
    results = run_tfidf_models(
        train_rows,
        dev_rows,
        output_dir,
        seed=args.seed,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    results.append(
        run_medbert_model(
            train_rows,
            dev_rows,
            output_dir,
            model_path=args.medbert_path.resolve(),
            batch_size=args.embedding_batch_size,
            seed=args.seed,
            bootstrap_replicates=args.bootstrap_replicates,
        )
    )
    write_stage3_summary(output_dir, results)

    complete = {
        "stage": "RQ1-B",
        "task_scope": "oracle_boundary_five_class_ipi_classification",
        "split": "dev",
        "test_opened": False,
        "models": results,
        "context_audit": context_audit,
        "wall_clock_seconds": time.perf_counter() - started,
        "label_status": LABEL_STATUS,
        "human_gold": False,
        "limitations": [
            "Single-annotator manually verified labels; human_gold is false.",
            "One fixed train/dev split and no multi-seed significance claim.",
            "Hyperparameters are selected on dev and the same dev predictions are reported.",
            "This is oracle-boundary category classification, not end-to-end detection.",
        ],
    }
    json_write(output_dir / "stage3_complete.json", complete)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "models": [result["model_id"] for result in results],
                "test_opened": False,
                "wall_clock_seconds": complete["wall_clock_seconds"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
