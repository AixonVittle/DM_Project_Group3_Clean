"""Run RQ2 IPI-context clustering and error-context analysis.

The experiment is strictly dev-only. Gold labels are never used as clustering
features; they are joined only after cluster assignments are frozen for
post-hoc interpretation. The sealed test split is never read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import normalize
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONTEXT_ROOT = PROJECT_ROOT / "05_experiments" / "derived_context"
RQ1_RESULTS = PROJECT_ROOT / "05_experiments" / "rq1_results"
PROCESSED_DATA = PROJECT_ROOT / "02_processed_data"
LABELS = ("AGE", "DURATION", "REL_TIME", "FAMILY", "OTHER_IPI")
LABEL_STATUS = "single_annotator_manually_verified_labels"
MARKER_PATTERN = re.compile(r"\[(?:PREV|TARGET|NEXT)(?::[^\]]*)?\]")


def build_parser() -> argparse.ArgumentParser:
    """Define the RQ2 clustering and interpretation CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RQ1_RESULTS.parent / "rq2_results",
    )
    parser.add_argument(
        "--medbert-path",
        type=Path,
        default=PROJECT_ROOT / "external_models" / "medbert-base-wwm-chinese",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[5, 6, 7, 8, 9, 10, 11, 12],
    )
    parser.add_argument(
        "--stability-seeds",
        type=int,
        nargs="+",
        default=[43, 44, 45, 46, 47],
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write into an existing output directory without deleting unrelated files.",
    )
    return parser


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty UTF-8 JSONL records and require object rows."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def json_write(path: Path, value: Any) -> None:
    """Write a stable, human-readable UTF-8 JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def jsonl_write(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write mapping rows as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write non-empty rows to a UTF-8 CSV file with a stable column union."""
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_text(row: Mapping[str, Any]) -> str:
    """Return context text without bracket markers for unsupervised learning."""
    text = MARKER_PATTERN.sub(" ", str(row["clustering_text_clean"]))
    return " ".join(text.split())


def load_context_split(split: str) -> list[dict[str, Any]]:
    """Load a dev-safe context split and enforce label-usage guards."""
    if split not in {"train", "dev"}:
        raise ValueError(f"RQ2 only permits train or dev, got {split!r}")
    path = CONTEXT_ROOT / f"{split}_span_context.jsonl"
    rows = load_jsonl(path)
    if not rows:
        raise ValueError(f"{path} is empty")
    ids = [str(row["span_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split}: duplicate span_id")
    for row in rows:
        if str(row.get("label_status")) != LABEL_STATUS:
            raise ValueError(f"{row['span_id']}: unexpected label_status")
        if bool(row.get("human_gold")):
            raise ValueError(f"{row['span_id']}: human_gold must remain false")
        if str(row.get("label_usage")) != "evaluation_only_not_clustering_feature":
            raise ValueError(f"{row['span_id']}: label usage policy mismatch")
        if str(row.get("entity_type")) not in LABELS:
            raise ValueError(f"{row['span_id']}: unsupported entity_type")
        if not model_text(row):
            raise ValueError(f"{row['span_id']}: empty clustering text")
    return rows


def assert_disjoint(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Reject span- or record-level leakage between train and dev."""
    train_span_ids = {str(row["span_id"]) for row in train_rows}
    dev_span_ids = {str(row["span_id"]) for row in dev_rows}
    train_record_ids = {str(row["record_id"]) for row in train_rows}
    dev_record_ids = {str(row["record_id"]) for row in dev_rows}
    span_overlap = len(train_span_ids & dev_span_ids)
    record_overlap = len(train_record_ids & dev_record_ids)
    if span_overlap or record_overlap:
        raise ValueError(
            f"train/dev leakage: span overlap={span_overlap}, record overlap={record_overlap}"
        )
    return {"span_id_overlap": span_overlap, "record_id_overlap": record_overlap}


def extract_full_context_embeddings(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_path: Path,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create L2-normalized MedBERT context embeddings without truncation."""
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True)
    model.to(device)
    model.eval()
    max_tokens = 0
    started = time.perf_counter()
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            encoded = tokenizer(
                [model_text(row) for row in batch],
                padding=True,
                truncation=False,
                return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special_mask = encoded.pop("special_tokens_mask")
            sequence_length = int(encoded["input_ids"].shape[1])
            max_tokens = max(max_tokens, sequence_length)
            limit = int(model.config.max_position_embeddings)
            if sequence_length > limit:
                raise ValueError(
                    f"RQ2 context requires {sequence_length} tokens, above model "
                    f"limit {limit}; silent truncation is forbidden"
                )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            hidden = model(**encoded).last_hidden_state.float()
            attention = encoded["attention_mask"].to(device).float()
            special = special_mask.to(device).float()
            mask = attention * (1.0 - special)
            if bool((mask.sum(dim=1) == 0).any()):
                raise ValueError("A context has no non-special tokens")
            pooled = (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(
                dim=1, keepdim=True
            )
            batches.append(pooled.cpu().numpy().astype(np.float32))
    matrix = np.concatenate(batches, axis=0)
    matrix = normalize(matrix, norm="l2", axis=1)
    return matrix, {
        "model_path": str(model_path.resolve()),
        "model_class": type(model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "device": device,
        "records": len(rows),
        "embedding_dimension": int(matrix.shape[1]),
        "max_encoded_tokens": int(max_tokens),
        "max_position_embeddings": int(model.config.max_position_embeddings),
        "truncation": False,
        "pooling": "attention-masked mean of all non-special final-layer token states",
        "normalization": "L2",
        "labels_used_as_features": False,
        "extraction_seconds": time.perf_counter() - started,
    }


def build_tfidf_svd_representation(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit TF-IDF and SVD on train, then transform dev without refitting."""
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform([model_text(row) for row in train_rows])
    dev_matrix = vectorizer.transform([model_text(row) for row in dev_rows])
    components = min(128, train_matrix.shape[1] - 1, len(dev_rows) - 1)
    if components < 2:
        raise ValueError("Insufficient features for TruncatedSVD")
    svd = TruncatedSVD(n_components=components, random_state=seed)
    train_reduced = svd.fit_transform(train_matrix)
    dev_reduced = svd.transform(dev_matrix)
    dev_reduced = normalize(dev_reduced, norm="l2", axis=1)
    return dev_reduced, {
        "vectorizer": {
            "analyzer": "char",
            "ngram_range": [1, 3],
            "min_df": 2,
            "max_features": 150_000,
            "sublinear_tf": True,
            "fit_split": "train",
            "transform_split": "dev",
            "feature_count": int(train_matrix.shape[1]),
        },
        "svd": {
            "n_components": components,
            "fit_split": "train",
            "transform_split": "dev",
            "explained_variance_ratio_sum": float(
                svd.explained_variance_ratio_.sum()
            ),
        },
        "normalization": "L2",
        "labels_used_as_features": False,
        "seconds": time.perf_counter() - started,
    }


def purity_score(gold: Sequence[str], clusters: np.ndarray) -> float:
    """Compute cluster purity as a post-hoc, evaluation-only diagnostic."""
    counts: dict[int, Counter[str]] = defaultdict(Counter)
    for label, cluster in zip(gold, clusters):
        counts[int(cluster)][str(label)] += 1
    return sum(max(counter.values()) for counter in counts.values()) / len(gold)


def run_kmeans(
    matrix: np.ndarray,
    k: int,
    *,
    seed: int,
    n_init: int = 20,
) -> KMeans:
    """Fit the shared K-Means configuration used by every representation."""
    return KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=n_init,
        max_iter=500,
        random_state=seed,
        algorithm="lloyd",
    ).fit(matrix)


def cluster_metrics(
    matrix: np.ndarray,
    gold_labels: Sequence[str],
    *,
    k: int,
    seed: int,
    stability_seeds: Sequence[int],
) -> tuple[KMeans, dict[str, Any]]:
    """Compute internal, stability, and post-hoc label-alignment metrics."""
    started = time.perf_counter()
    model = run_kmeans(matrix, k, seed=seed)
    assignments = model.labels_.astype(np.int64)
    stability_values: list[float] = []
    for alternate_seed in stability_seeds:
        alternate = run_kmeans(matrix, k, seed=alternate_seed, n_init=10)
        stability_values.append(
            float(adjusted_rand_score(assignments, alternate.labels_))
        )
    metrics = {
        "k": k,
        "records": len(matrix),
        "silhouette_cosine": float(
            silhouette_score(matrix, assignments, metric="cosine")
        ),
        "davies_bouldin": float(davies_bouldin_score(matrix, assignments)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, assignments)),
        "stability_mean_ari": float(np.mean(stability_values)),
        "stability_min_ari": float(np.min(stability_values)),
        "stability_max_ari": float(np.max(stability_values)),
        "nmi_with_gold_label_evaluation_only": float(
            normalized_mutual_info_score(gold_labels, assignments)
        ),
        "ari_with_gold_label_evaluation_only": float(
            adjusted_rand_score(gold_labels, assignments)
        ),
        "cluster_purity_evaluation_only": float(
            purity_score(gold_labels, assignments)
        ),
        "seconds": time.perf_counter() - started,
    }
    return model, metrics


def confusion_group(true_label: str, predicted_label: str) -> str:
    """Map a Stage 3 confusion pair to a stable analysis label."""
    pair = frozenset((true_label, predicted_label))
    if pair == frozenset(("AGE", "DURATION")):
        return "AGE_DURATION"
    if pair == frozenset(("REL_TIME", "DURATION")):
        return "REL_TIME_DURATION"
    if pair == frozenset(("AGE", "REL_TIME")):
        return "AGE_REL_TIME"
    if pair == frozenset(("FAMILY", "AGE")):
        return "FAMILY_AGE"
    return f"{true_label}_TO_{predicted_label}"


def load_stage3_predictions() -> dict[str, dict[str, Any]]:
    """Load frozen Stage 3 dev predictions keyed by unique span ID."""
    path = (
        RQ1_RESULTS
        / "stage3"
        / "S3_medbert_context_linear"
        / "dev_predictions.jsonl"
    )
    rows = load_jsonl(path)
    output = {str(row["span_id"]): row for row in rows}
    if len(output) != len(rows):
        raise ValueError("Duplicate span_id in S3 dev predictions")
    return output


def cluster_interpretation_rows(
    rows: Sequence[Mapping[str, Any]],
    matrix: np.ndarray,
    model: KMeans,
    *,
    representation_id: str,
    stage3_predictions: Mapping[str, Mapping[str, Any]],
    assignments: Sequence[int] | np.ndarray | None = None,
    top_terms: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Describe each cluster with label mix, terms, examples, and errors."""
    if assignments is None:
        assignments = model.labels_
    assignments = np.asarray(assignments, dtype=np.int64)
    if assignments.shape != (len(rows),):
        raise ValueError(
            f"Cluster assignments must have shape ({len(rows)},), "
            f"got {assignments.shape}"
        )
    centers = model.cluster_centers_
    vectors = matrix
    if hasattr(vectors, "toarray"):
        vectors = vectors.toarray()

    cleaned_texts = [model_text(row) for row in rows]
    count_vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        max_features=50_000,
        dtype=np.int64,
    )
    count_matrix = count_vectorizer.fit_transform(cleaned_texts)
    terms = count_vectorizer.get_feature_names_out()
    global_counts = np.asarray(count_matrix.sum(axis=0)).ravel()
    total_global = max(int(global_counts.sum()), 1)

    mix_rows: list[dict[str, Any]] = []
    keyword_rows: list[dict[str, Any]] = []
    example_rows: list[dict[str, Any]] = []
    for cluster_id in range(model.n_clusters):
        indices = np.flatnonzero(assignments == cluster_id)
        if len(indices) == 0:
            continue
        cluster_counts = np.asarray(
            count_matrix[indices].sum(axis=0)
        ).ravel()
        total_cluster = max(int(cluster_counts.sum()), 1)
        enrichment = (cluster_counts + 1.0) / (total_cluster + len(terms))
        background = (global_counts + 1.0) / (total_global + len(terms))
        scores = np.log(enrichment / background)
        order = np.argsort(scores)[::-1][:top_terms]
        keywords = [str(terms[index]) for index in order]

        label_counts = Counter(str(rows[index]["entity_type"]) for index in indices)
        confusion_counts: Counter[str] = Counter()
        errors = 0
        for index in indices:
            prediction = stage3_predictions[str(rows[index]["span_id"])]
            if not bool(prediction["correct"]):
                errors += 1
                confusion_counts[
                    confusion_group(
                        str(prediction["true_label"]),
                        str(prediction["predicted_label"]),
                    )
                ] += 1

        for label in LABELS:
            mix_rows.append(
                {
                    "representation_id": representation_id,
                    "cluster_id": cluster_id,
                    "cluster_size": int(len(indices)),
                    "entity_type": label,
                    "count": int(label_counts[label]),
                    "share_within_cluster": float(
                        label_counts[label] / len(indices)
                    ),
                }
            )
        keyword_rows.append(
            {
                "representation_id": representation_id,
                "cluster_id": cluster_id,
                "cluster_size": int(len(indices)),
                "dominant_entity_type": label_counts.most_common(1)[0][0],
                "dominant_entity_share": float(
                    label_counts.most_common(1)[0][1] / len(indices)
                ),
                "category_error_count": int(errors),
                "category_error_rate": float(errors / len(indices)),
                "top_confusion": (
                    confusion_counts.most_common(1)[0][0]
                    if confusion_counts
                    else ""
                ),
                "top_confusion_count": (
                    int(confusion_counts.most_common(1)[0][1])
                    if confusion_counts
                    else 0
                ),
                "top_keywords": " | ".join(keywords),
            }
        )

        centroid = centers[cluster_id]
        distances = np.linalg.norm(vectors[indices] - centroid, axis=1)
        representative_indices = indices[np.argsort(distances)[:5]]
        for rank, index in enumerate(representative_indices, start=1):
            prediction = stage3_predictions[str(rows[index]["span_id"])]
            example_rows.append(
                {
                    "representation_id": representation_id,
                    "cluster_id": cluster_id,
                    "rank": rank,
                    "distance_to_centroid": float(
                        np.linalg.norm(vectors[index] - centroid)
                    ),
                    "span_id": str(rows[index]["span_id"]),
                    "dataset_source": str(rows[index]["dataset_source"]),
                    "entity_type": str(rows[index]["entity_type"]),
                    "span_text": str(rows[index]["span_text"]),
                    "target_sentence": str(rows[index]["target_sentence"]),
                    "previous_turn": str(
                        (rows[index].get("previous_turn") or {}).get("text", "")
                    ),
                    "next_turn": str(
                        (rows[index].get("next_turn") or {}).get("text", "")
                    ),
                    "s3_predicted_label": str(prediction["predicted_label"]),
                    "s3_correct": bool(prediction["correct"]),
                }
            )
    return mix_rows, keyword_rows, example_rows


def category_error_rows(
    rows: Sequence[Mapping[str, Any]],
    tfidf_assignments: np.ndarray,
    medbert_assignments: np.ndarray,
    stage3_predictions: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach frozen Stage 3 category errors to both representation clusters."""

    output: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        prediction = stage3_predictions[str(row["span_id"])]
        if bool(prediction["correct"]):
            continue
        output.append(
            {
                "span_id": str(row["span_id"]),
                "record_id": str(row["record_id"]),
                "dataset_source": str(row["dataset_source"]),
                "span_text": str(row["span_text"]),
                "target_sentence": str(row["target_sentence"]),
                "previous_turn": str(
                    (row.get("previous_turn") or {}).get("text", "")
                ),
                "next_turn": str((row.get("next_turn") or {}).get("text", "")),
                "true_label": str(prediction["true_label"]),
                "predicted_label": str(prediction["predicted_label"]),
                "confusion_group": confusion_group(
                    str(prediction["true_label"]),
                    str(prediction["predicted_label"]),
                ),
                "tfidf_cluster_id": int(tfidf_assignments[index]),
                "medbert_cluster_id": int(medbert_assignments[index]),
            }
        )
    return output


def group_error_counts(error_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize category-confusion groups for the clustering error analysis."""

    counts = Counter(str(row["confusion_group"]) for row in error_rows)
    return [
        {"confusion_group": group, "count": count}
        for group, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]


def span_key(span: Mapping[str, Any]) -> tuple[int, int, str]:
    """Return the stable typed-span key used for exact matching."""

    return int(span["start"]), int(span["end"]), str(span["entity_type"])


def overlap(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
    """Return the character overlap length of two half-open spans."""

    return max(
        0,
        min(int(left["end"]), int(right["end"]))
        - max(int(left["start"]), int(right["start"])),
    )


def span_distance(left: Mapping[str, Any], right: Mapping[str, Any]) -> int:
    """Return zero for overlap and character distance otherwise."""

    if overlap(left, right) > 0:
        return 0
    if int(left["end"]) <= int(right["start"]):
        return int(right["start"]) - int(left["end"])
    return int(left["start"]) - int(right["end"])


def best_span_pair(
    gold_span: Mapping[str, Any],
    predicted_spans: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Choose the closest overlapping prediction for an error-audit gold span."""

    candidates = [
        span for span in predicted_spans if overlap(gold_span, span) > 0
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda span: (
            overlap(gold_span, span),
            -span_distance(gold_span, span),
            -abs(int(span["start"]) - int(gold_span["start"])),
            -abs(int(span["end"]) - int(gold_span["end"])),
        ),
    )


def load_frozen_rq1a_counts() -> dict[str, int]:
    path = RQ1_RESULTS / "stage2" / "C2_bert_base_chinese_full" / "metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8"))
    summary = metrics["dev_summary"]
    return {
        "strict_tp": int(summary["strict_tp"]),
        "strict_fp": int(summary["strict_fp"]),
        "strict_fn": int(summary["strict_fn"]),
        "boundary_correct_type_wrong": int(summary["boundary_correct_type_wrong"]),
        "type_correct_boundary_wrong": int(summary["type_correct_boundary_wrong"]),
    }


def build_rq1a_error_audit() -> list[dict[str, Any]]:
    prediction_path = (
        RQ1_RESULTS
        / "stage2"
        / "C2_bert_base_chinese_full"
        / "dev_predictions.jsonl"
    )
    predictions = load_jsonl(prediction_path)
    records = load_jsonl(PROCESSED_DATA / "dev.jsonl")
    by_dialogue: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_dialogue[str(record["dialogue_id"])].append(record)
    ordered_by_dialogue: dict[str, list[dict[str, Any]]] = {}
    for dialogue_id, dialogue_rows in by_dialogue.items():
        ordered_by_dialogue[dialogue_id] = sorted(
            dialogue_rows,
            key=lambda item: int(str(item["id"]).rsplit(":", 1)[-1]),
        )
    position = {}
    for dialogue_id, dialogue_rows in ordered_by_dialogue.items():
        for index, record in enumerate(dialogue_rows):
            position[str(record["id"])] = (dialogue_id, index)

    output: list[dict[str, Any]] = []
    for prediction in predictions:
        record_id = str(prediction["id"])
        dialogue_id, index = position[record_id]
        dialogue_rows = ordered_by_dialogue[dialogue_id]
        previous = dialogue_rows[index - 1] if index > 0 else None
        following = (
            dialogue_rows[index + 1] if index + 1 < len(dialogue_rows) else None
        )
        gold = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in prediction.get("gold_spans", [])
        ]
        predicted = [
            {
                "start": int(span["start"]),
                "end": int(span["end"]),
                "entity_type": str(span["entity_type"]),
            }
            for span in prediction.get("predicted_spans", [])
        ]
        gold_state = [dict(span, matched=False) for span in gold]
        predicted_state = [dict(span, matched=False) for span in predicted]

        # The frozen evaluator uses set-based exact typed matching. Reproduce
        # that first so this contextual audit never changes the headline counts.
        for gold_span in gold_state:
            exact = next(
                (
                    span
                    for span in predicted_state
                    if not span["matched"] and span_key(span) == span_key(gold_span)
                ),
                None,
            )
            if exact is not None:
                gold_span["matched"] = True
                exact["matched"] = True

        def append_pair(
            error_type: str,
            gold_span: Mapping[str, Any],
            predicted_span: Mapping[str, Any],
        ) -> None:
            output.append(
                {
                    "record_id": record_id,
                    "dataset_source": str(prediction.get("dataset_source", "")),
                    "error_type": error_type,
                    "gold_label": str(gold_span["entity_type"]),
                    "predicted_label": str(predicted_span["entity_type"]),
                    "gold_span_text": str(
                        prediction["text"][
                            int(gold_span["start"]) : int(gold_span["end"])
                        ]
                    ),
                    "predicted_span_text": str(
                        prediction["text"][
                            int(predicted_span["start"]) : int(predicted_span["end"])
                        ]
                    ),
                    "span_text": str(
                        prediction["text"][
                            int(predicted_span["start"]) : int(predicted_span["end"])
                        ]
                    ),
                    "target_sentence": str(prediction["text"]),
                    "previous_turn": (
                        str(previous.get("text", "")) if previous is not None else ""
                    ),
                    "next_turn": (
                        str(following.get("text", "")) if following is not None else ""
                    ),
                    "gold_start": int(gold_span["start"]),
                    "gold_end": int(gold_span["end"]),
                    "predicted_start": int(predicted_span["start"]),
                    "predicted_end": int(predicted_span["end"]),
                    "overlap_chars": overlap(gold_span, predicted_span),
                    "strict_fp_contribution": 1,
                    "strict_fn_contribution": 1,
                }
            )

        # Exact boundaries with a different type are unambiguous one-to-one
        # paired errors and correspond exactly to the evaluator's diagnostic.
        for predicted_span in predicted_state:
            if predicted_span["matched"]:
                continue
            exact_boundary = next(
                (
                    span
                    for span in gold_state
                    if not span["matched"]
                    and int(span["start"]) == int(predicted_span["start"])
                    and int(span["end"]) == int(predicted_span["end"])
                ),
                None,
            )
            if exact_boundary is not None:
                exact_boundary["matched"] = True
                predicted_span["matched"] = True
                append_pair(
                    "type_error_exact_boundary",
                    exact_boundary,
                    predicted_span,
                )

        # Remaining partial overlaps are paired once. The category records
        # whether the type was right, but the observation contributes one FP
        # and one FN in the frozen strict metric.
        for gold_span in gold_state:
            if gold_span["matched"]:
                continue
            remaining_predictions = [
                span for span in predicted_state if not span["matched"]
            ]
            predicted_span = best_span_pair(gold_span, remaining_predictions)
            if predicted_span is None:
                continue
            gold_span["matched"] = True
            predicted_span["matched"] = True
            append_pair(
                (
                    "boundary_error_same_type_overlap"
                    if str(gold_span["entity_type"])
                    == str(predicted_span["entity_type"])
                    else "boundary_error_type_mismatch_overlap"
                ),
                gold_span,
                predicted_span,
            )

        for predicted_span in predicted_state:
            if predicted_span["matched"]:
                continue
            predicted_text = str(
                prediction["text"][
                    int(predicted_span["start"]) : int(predicted_span["end"])
                ]
            )
            output.append(
                {
                    "record_id": record_id,
                    "dataset_source": str(prediction.get("dataset_source", "")),
                    "error_type": "false_positive",
                    "gold_label": "",
                    "predicted_label": str(predicted_span["entity_type"]),
                    "gold_span_text": "",
                    "predicted_span_text": predicted_text,
                    "span_text": predicted_text,
                    "target_sentence": str(prediction["text"]),
                    "previous_turn": (
                        str(previous.get("text", "")) if previous is not None else ""
                    ),
                    "next_turn": (
                        str(following.get("text", "")) if following is not None else ""
                    ),
                    "gold_start": "",
                    "gold_end": "",
                    "predicted_start": int(predicted_span["start"]),
                    "predicted_end": int(predicted_span["end"]),
                    "overlap_chars": 0,
                    "strict_fp_contribution": 1,
                    "strict_fn_contribution": 0,
                }
            )

        for gold_span in gold_state:
            if gold_span["matched"]:
                continue
            gold_text = str(
                prediction["text"][
                    int(gold_span["start"]) : int(gold_span["end"])
                ]
            )
            output.append(
                {
                    "record_id": record_id,
                    "dataset_source": str(prediction.get("dataset_source", "")),
                    "error_type": "false_negative",
                    "gold_label": str(gold_span["entity_type"]),
                    "predicted_label": "",
                    "gold_span_text": gold_text,
                    "predicted_span_text": "",
                    "span_text": gold_text,
                    "target_sentence": str(prediction["text"]),
                    "previous_turn": (
                        str(previous.get("text", "")) if previous is not None else ""
                    ),
                    "next_turn": (
                        str(following.get("text", "")) if following is not None else ""
                    ),
                    "gold_start": int(gold_span["start"]),
                    "gold_end": int(gold_span["end"]),
                    "predicted_start": "",
                    "predicted_end": "",
                    "overlap_chars": 0,
                    "strict_fp_contribution": 0,
                    "strict_fn_contribution": 1,
                }
            )
    return output


def choose_selected_metrics(
    metrics_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    selected: dict[str, Mapping[str, Any]] = {}
    for representation_id in sorted(
        {str(row["representation_id"]) for row in metrics_rows}
    ):
        candidates = [
            row
            for row in metrics_rows
            if str(row["representation_id"]) == representation_id
        ]
        selected[representation_id] = max(
            candidates,
            key=lambda row: (
                float(row["silhouette_cosine"]),
                float(row["stability_mean_ari"]),
                -int(row["k"]),
            ),
        )
    return selected


def summary_rows(
    metrics_rows: Sequence[Mapping[str, Any]],
    selected: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for representation_id in sorted(selected):
        rows = [
            row
            for row in metrics_rows
            if str(row["representation_id"]) == representation_id
        ]
        selected_row = selected[representation_id]
        reference = next(row for row in rows if int(row["k"]) == 5)
        for status, row in (("selected_by_silhouette", selected_row), ("k5_reference", reference)):
            output.append(
                {
                    "representation_id": representation_id,
                    "selection_status": status,
                    **{key: value for key, value in row.items() if key != "representation_id"},
                }
            )
    return output


def main() -> None:
    """Run RQ2 clustering with labels used only after assignments are frozen."""

    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite non-empty {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    started = time.perf_counter()

    train_rows = load_context_split("train")
    dev_rows = load_context_split("dev")
    overlap_audit = assert_disjoint(train_rows, dev_rows)
    stage3_predictions = load_stage3_predictions()
    if set(stage3_predictions) != {str(row["span_id"]) for row in dev_rows}:
        raise ValueError("S3 prediction span IDs do not exactly match dev context rows")

    medbert_matrix, medbert_metadata = extract_full_context_embeddings(
        dev_rows,
        model_path=args.medbert_path.resolve(),
        batch_size=args.embedding_batch_size,
    )
    tfidf_matrix, tfidf_metadata = build_tfidf_svd_representation(
        train_rows,
        dev_rows,
        seed=args.seed,
    )
    if tfidf_matrix.shape[0] != len(dev_rows) or medbert_matrix.shape[0] != len(dev_rows):
        raise ValueError("Representation row count mismatch")
    np.savez_compressed(
        output_dir / "dev_clustering_representations.npz",
        tfidf_svd=tfidf_matrix.astype(np.float32),
        medbert_full_context=medbert_matrix.astype(np.float32),
    )

    gold_labels = [str(row["entity_type"]) for row in dev_rows]
    representations = {
        "T1_tfidf_svd": tfidf_matrix,
        "M1_medbert_full_context": medbert_matrix,
    }
    metrics_rows: list[dict[str, Any]] = []
    fitted_models: dict[tuple[str, int], KMeans] = {}
    for representation_id, matrix in representations.items():
        for k in args.k_values:
            model, metrics = cluster_metrics(
                matrix,
                gold_labels,
                k=int(k),
                seed=args.seed,
                stability_seeds=args.stability_seeds,
            )
            fitted_models[(representation_id, int(k))] = model
            metrics_rows.append(
                {
                    "representation_id": representation_id,
                    **metrics,
                }
            )
    selected = choose_selected_metrics(metrics_rows)

    mix_all: list[dict[str, Any]] = []
    keyword_all: list[dict[str, Any]] = []
    examples_all: list[dict[str, Any]] = []
    assignments: dict[str, np.ndarray] = {}
    for representation_id, selected_row in selected.items():
        k = int(selected_row["k"])
        model = fitted_models[(representation_id, k)]
        assignments[representation_id] = np.asarray(
            model.predict(representations[representation_id]),
            dtype=np.int64,
        )
        mix_rows, keyword_rows, example_rows = cluster_interpretation_rows(
            dev_rows,
            representations[representation_id],
            model,
            representation_id=representation_id,
            stage3_predictions=stage3_predictions,
            assignments=assignments[representation_id],
        )
        mix_all.extend(mix_rows)
        keyword_all.extend(keyword_rows)
        examples_all.extend(example_rows)

    tfidf_assignments = assignments["T1_tfidf_svd"]
    medbert_assignments = assignments["M1_medbert_full_context"]
    error_rows = category_error_rows(
        dev_rows,
        tfidf_assignments,
        medbert_assignments,
        stage3_predictions,
    )
    rq1a_errors = build_rq1a_error_audit()
    frozen_rq1a_counts = load_frozen_rq1a_counts()
    reconciled_strict_fp = sum(
        int(row["strict_fp_contribution"]) for row in rq1a_errors
    )
    reconciled_strict_fn = sum(
        int(row["strict_fn_contribution"]) for row in rq1a_errors
    )
    if reconciled_strict_fp != frozen_rq1a_counts["strict_fp"]:
        raise ValueError(
            "RQ1-A audit FP reconciliation failed: "
            f"{reconciled_strict_fp} != {frozen_rq1a_counts['strict_fp']}"
        )
    if reconciled_strict_fn != frozen_rq1a_counts["strict_fn"]:
        raise ValueError(
            "RQ1-A audit FN reconciliation failed: "
            f"{reconciled_strict_fn} != {frozen_rq1a_counts['strict_fn']}"
        )

    write_csv(output_dir / "rq2_k_selection.csv", metrics_rows)
    write_csv(output_dir / "rq2_selected_summary.csv", summary_rows(metrics_rows, selected))
    write_csv(output_dir / "rq2_cluster_label_mix.csv", mix_all)
    write_csv(output_dir / "rq2_cluster_keywords.csv", keyword_all)
    write_csv(output_dir / "rq2_cluster_examples.csv", examples_all)
    write_csv(output_dir / "rq2_category_errors.csv", error_rows)
    write_csv(output_dir / "rq2_category_error_counts.csv", group_error_counts(error_rows))
    write_csv(output_dir / "rq2_rq1a_error_audit.csv", rq1a_errors)

    rq1a_error_counts = Counter(str(row["error_type"]) for row in rq1a_errors)
    audit = {
        "artifact": "rq2-dev-context-clustering-audit",
        "split": "dev",
        "test_opened": False,
        "train_context_rows": len(train_rows),
        "dev_context_rows": len(dev_rows),
        "train_label_counts": dict(Counter(str(row["entity_type"]) for row in train_rows)),
        "dev_label_counts": dict(Counter(gold_labels)),
        "train_dev_disjoint": overlap_audit,
        "labels_used_as_clustering_features": False,
        "label_usage": "evaluation only after cluster assignments are frozen",
        "tfidf_training_uses_train_context_without_labels": True,
        "medbert_encoder_frozen": True,
        "medbert_truncation": False,
        "same_dev_rows_for_all_representations": True,
        "selected_models": {
            key: {
                "k": int(value["k"]),
                "selection_rule": "highest dev silhouette; stability breaks ties",
                "silhouette_cosine": float(value["silhouette_cosine"]),
                "stability_mean_ari": float(value["stability_mean_ari"]),
                "nmi_with_gold_evaluation_only": float(
                    value["nmi_with_gold_label_evaluation_only"]
                ),
                "ari_with_gold_evaluation_only": float(
                    value["ari_with_gold_label_evaluation_only"]
                ),
                "purity_evaluation_only": float(
                    value["cluster_purity_evaluation_only"]
                ),
            }
            for key, value in selected.items()
        },
        "context_sha256": {
            "train": sha256_file(CONTEXT_ROOT / "train_span_context.jsonl"),
            "dev": sha256_file(CONTEXT_ROOT / "dev_span_context.jsonl"),
        },
        "tfidf_metadata": tfidf_metadata,
        "medbert_metadata": medbert_metadata,
        "category_error_count": len(error_rows),
        "rq1a_error_count": len(rq1a_errors),
        "rq1a_error_type_counts": dict(sorted(rq1a_error_counts.items())),
        "rq1a_audit_reconciliation": {
            "matching_policy": (
                "record-local one-to-one pairing; exact typed matches first, "
                "then exact-boundary type errors, then partial-overlap errors, "
                "then unmatched FP/FN observations"
            ),
            "paired_error_observations": sum(
                int(row["strict_fp_contribution"])
                + int(row["strict_fn_contribution"])
                == 2
                for row in rq1a_errors
            ),
            "strict_fp_observed": reconciled_strict_fp,
            "strict_fp_frozen_evaluator": frozen_rq1a_counts["strict_fp"],
            "strict_fn_observed": reconciled_strict_fn,
            "strict_fn_frozen_evaluator": frozen_rq1a_counts["strict_fn"],
            "boundary_correct_type_wrong_frozen_evaluator": frozen_rq1a_counts[
                "boundary_correct_type_wrong"
            ],
            "type_correct_boundary_wrong_frozen_evaluator": frozen_rq1a_counts[
                "type_correct_boundary_wrong"
            ],
            "type_correct_boundary_wrong_note": (
                "The frozen evaluator diagnostic is not an exclusive one-to-one "
                "pair count and is therefore not summed with FP/FN audit rows."
            ),
        },
        "wall_clock_seconds": time.perf_counter() - started,
        "label_status": LABEL_STATUS,
        "human_gold": False,
        "limitations": [
            "Clustering is an offline dev-only error-analysis experiment.",
            "Gold labels are used only after assignments are frozen.",
            "Silhouette comparison across representation geometries is descriptive, not a statistical proof.",
            "Cluster labels are post-hoc interpretations and are not detector outputs.",
            "No test split was opened.",
        ],
    }
    json_write(output_dir / "rq2_complete.json", audit)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "dev_rows": len(dev_rows),
                "selected": audit["selected_models"],
                "category_errors": len(error_rows),
                "rq1a_errors": len(rq1a_errors),
                "test_opened": False,
                "wall_clock_seconds": audit["wall_clock_seconds"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
