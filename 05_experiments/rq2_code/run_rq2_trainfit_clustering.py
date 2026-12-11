"""Train-fit, Dev-evaluate RQ2 context clustering.

Protocol:
* Representation fitting and K-Means fitting use Train context only.
* K is selected with Train-only unsupervised criteria.
* Dev is transformed and assigned without refitting K-Means.
* Gold entity labels are joined only after Dev assignments are frozen.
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

from run_rq2_context_clustering import (
    CONTEXT_ROOT,
    LABELS,
    LABEL_STATUS,
    PROJECT_ROOT,
    RQ1_RESULTS,
    assert_disjoint,
    category_error_rows,
    confusion_group,
    extract_full_context_embeddings,
    group_error_counts,
    json_write,
    load_context_split,
    load_jsonl,
    load_stage3_predictions,
    model_text,
    purity_score,
    run_kmeans,
    set_seed,
    sha256_file,
    write_csv,
)


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "05_experiments" / "rq2_results_trainfit"
STAGE4_ERROR_DETAILS = (
    RQ1_RESULTS / "stage4" / "stage4_error_details.csv"
)


def build_parser() -> argparse.ArgumentParser:
    """Define the train-fit RQ2 experiment CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--medbert-path",
        type=Path,
        default=PROJECT_ROOT / "external_models" / "medbert-base-wwm-chinese",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--embedding-batch-size", type=int, default=128)
    parser.add_argument(
        "--k-values", type=int, nargs="+", default=[5, 6, 7, 8, 9, 10, 11, 12]
    )
    parser.add_argument(
        "--stability-seeds", type=int, nargs="+", default=[43, 44, 45, 46, 47]
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def build_tfidf_train_dev(
    train_rows: Sequence[Mapping[str, Any]],
    dev_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Fit TF-IDF and SVD on train and transform dev without leakage."""
    started = time.perf_counter()
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_sparse = vectorizer.fit_transform([model_text(row) for row in train_rows])
    dev_sparse = vectorizer.transform([model_text(row) for row in dev_rows])
    components = min(128, train_sparse.shape[1] - 1, len(train_rows) - 1)
    if components < 2:
        raise ValueError("Insufficient features for TruncatedSVD")
    svd = TruncatedSVD(n_components=components, random_state=seed)
    train_matrix = svd.fit_transform(train_sparse)
    dev_matrix = svd.transform(dev_sparse)
    train_matrix = normalize(train_matrix, norm="l2", axis=1).astype(np.float32)
    dev_matrix = normalize(dev_matrix, norm="l2", axis=1).astype(np.float32)
    artifacts = {
        "vectorizer": vectorizer,
        "svd": svd,
    }
    return train_matrix, dev_matrix, {
        "vectorizer": {
            "analyzer": "char",
            "ngram_range": [1, 3],
            "min_df": 2,
            "max_features": 150_000,
            "sublinear_tf": True,
            "feature_count": int(train_sparse.shape[1]),
            "fit_split": "train",
            "transform_split": "dev",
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
    }, artifacts


def train_k_selection_metrics(
    matrix: np.ndarray,
    *,
    k: int,
    seed: int,
    stability_seeds: Sequence[int],
) -> tuple[Any, dict[str, Any]]:
    """Evaluate candidate K values using train-only unsupervised criteria."""
    started = time.perf_counter()
    model = run_kmeans(matrix, k, seed=seed)
    assignments = model.labels_.astype(np.int64)
    stability_values: list[float] = []
    for alternate_seed in stability_seeds:
        alternate = run_kmeans(matrix, k, seed=alternate_seed, n_init=10)
        stability_values.append(
            float(adjusted_rand_score(assignments, alternate.labels_))
        )
    return model, {
        "k": int(k),
        "fit_split": "train",
        "train_records": len(matrix),
        "silhouette_cosine": float(
            silhouette_score(matrix, assignments, metric="cosine")
        ),
        "davies_bouldin": float(davies_bouldin_score(matrix, assignments)),
        "calinski_harabasz": float(calinski_harabasz_score(matrix, assignments)),
        "stability_mean_ari": float(np.mean(stability_values)),
        "stability_min_ari": float(np.min(stability_values)),
        "stability_max_ari": float(np.max(stability_values)),
        "seconds": time.perf_counter() - started,
    }


def choose_train_k(rows: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Choose K by silhouette, then stability, then the smaller cluster count."""
    selected: dict[str, Mapping[str, Any]] = {}
    representations = sorted({str(row["representation_id"]) for row in rows})
    for representation_id in representations:
        candidates = [
            row for row in rows if str(row["representation_id"]) == representation_id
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


def dev_metrics(
    train_matrix: np.ndarray,
    dev_matrix: np.ndarray,
    dev_gold: Sequence[str],
    model: Any,
    *,
    k: int,
    seed: int,
    stability_seeds: Sequence[int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Assign frozen dev rows with train-fit models and report diagnostics."""
    dev_assignments = model.predict(dev_matrix).astype(np.int64)
    stability_values: list[float] = []
    for alternate_seed in stability_seeds:
        alternate = run_kmeans(train_matrix, k, seed=alternate_seed, n_init=10)
        alternate_dev = alternate.predict(dev_matrix).astype(np.int64)
        stability_values.append(
            float(adjusted_rand_score(dev_assignments, alternate_dev))
        )
    return dev_assignments, {
        "k": int(k),
        "evaluation_split": "dev",
        "dev_records": len(dev_matrix),
        "silhouette_cosine": float(
            silhouette_score(dev_matrix, dev_assignments, metric="cosine")
        ),
        "davies_bouldin": float(
            davies_bouldin_score(dev_matrix, dev_assignments)
        ),
        "calinski_harabasz": float(
            calinski_harabasz_score(dev_matrix, dev_assignments)
        ),
        "stability_mean_ari": float(np.mean(stability_values)),
        "stability_min_ari": float(np.min(stability_values)),
        "stability_max_ari": float(np.max(stability_values)),
        "nmi_with_gold_evaluation_only": float(
            normalized_mutual_info_score(dev_gold, dev_assignments)
        ),
        "ari_with_gold_evaluation_only": float(
            adjusted_rand_score(dev_gold, dev_assignments)
        ),
        "cluster_purity_evaluation_only": float(
            purity_score(dev_gold, dev_assignments)
        ),
    }


def cluster_interpretation(
    dev_rows: Sequence[Mapping[str, Any]],
    dev_matrix: np.ndarray,
    assignments: np.ndarray,
    model: Any,
    *,
    representation_id: str,
    stage3_predictions: Mapping[str, Mapping[str, Any]],
    top_terms: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Interpret fitted clusters after assignments have been frozen."""
    vectors = dev_matrix.toarray() if hasattr(dev_matrix, "toarray") else dev_matrix
    cleaned_texts = [model_text(row) for row in dev_rows]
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
    for cluster_id in range(int(model.n_clusters)):
        indices = np.flatnonzero(assignments == cluster_id)
        if len(indices) == 0:
            keyword_rows.append(
                {
                    "representation_id": representation_id,
                    "cluster_id": cluster_id,
                    "cluster_size": 0,
                    "dominant_entity_type": "",
                    "dominant_entity_share": 0.0,
                    "category_error_count": 0,
                    "category_error_rate": 0.0,
                    "top_confusion": "",
                    "top_confusion_count": 0,
                    "top_keywords": "",
                }
            )
            continue
        cluster_counts = np.asarray(count_matrix[indices].sum(axis=0)).ravel()
        total_cluster = max(int(cluster_counts.sum()), 1)
        enrichment = (cluster_counts + 1.0) / (total_cluster + len(terms))
        background = (global_counts + 1.0) / (total_global + len(terms))
        scores = np.log(enrichment / background)
        keywords = [
            str(terms[index])
            for index in np.argsort(scores)[::-1][:top_terms]
        ]
        label_counts = Counter(str(dev_rows[index]["entity_type"]) for index in indices)
        confusion_counts: Counter[str] = Counter()
        errors = 0
        for index in indices:
            prediction = stage3_predictions[str(dev_rows[index]["span_id"])]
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
        dominant_label, dominant_count = label_counts.most_common(1)[0]
        keyword_rows.append(
            {
                "representation_id": representation_id,
                "cluster_id": cluster_id,
                "cluster_size": int(len(indices)),
                "dominant_entity_type": dominant_label,
                "dominant_entity_share": float(dominant_count / len(indices)),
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
        centroid = model.cluster_centers_[cluster_id]
        distances = np.linalg.norm(vectors[indices] - centroid, axis=1)
        for rank, relative_index in enumerate(
            np.argsort(distances)[:5], start=1
        ):
            index = int(indices[relative_index])
            prediction = stage3_predictions[str(dev_rows[index]["span_id"])]
            example_rows.append(
                {
                    "representation_id": representation_id,
                    "cluster_id": cluster_id,
                    "rank": rank,
                    "distance_to_centroid": float(distances[relative_index]),
                    "span_id": str(dev_rows[index]["span_id"]),
                    "dataset_source": str(dev_rows[index]["dataset_source"]),
                    "entity_type": str(dev_rows[index]["entity_type"]),
                    "span_text": str(dev_rows[index]["span_text"]),
                    "target_sentence": str(dev_rows[index]["target_sentence"]),
                    "previous_turn": str(
                        (dev_rows[index].get("previous_turn") or {}).get(
                            "text", ""
                        )
                    ),
                    "next_turn": str(
                        (dev_rows[index].get("next_turn") or {}).get("text", "")
                    ),
                    "s3_predicted_label": str(prediction["predicted_label"]),
                    "s3_correct": bool(prediction["correct"]),
                }
            )
    return mix_rows, keyword_rows, example_rows


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def optional_int(value: Any) -> int | None:
    text = str(value).strip()
    return int(text) if text else None


def map_stage4_errors_to_clusters(
    dev_rows: Sequence[Mapping[str, Any]],
    assignments: Mapping[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map frozen Dev errors to train-fitted cluster assignments.

    Exact gold spans are preferred, with the audited predicted-span fallback
    used only when no unique exact match exists.
    """

    error_rows = load_csv_rows(STAGE4_ERROR_DETAILS)
    if not error_rows:
        return [], []
    by_record: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in dev_rows:
        by_record[str(row["record_id"])].append(row)
    mapped: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    for error in error_rows:
        record_id = str(error["record_id"])
        gold_start = optional_int(error.get("gold_start"))
        gold_end = optional_int(error.get("gold_end"))
        predicted_start = optional_int(error.get("stage2_start"))
        predicted_end = optional_int(error.get("stage2_end"))
        candidates = by_record.get(record_id, [])
        matched: Mapping[str, Any] | None = None
        mapping_reason = "unassigned_no_gold"
        if gold_start is not None and gold_end is not None:
            exact = [
                row
                for row in candidates
                if int(row["span_start"]) == gold_start
                and int(row["span_end"]) == gold_end
            ]
            if len(exact) == 1:
                matched = exact[0]
                mapping_reason = "exact_gold_span"
        if (
            matched is None
            and predicted_start is not None
            and predicted_end is not None
        ):
            overlapping = [
                row
                for row in candidates
                if max(
                    0,
                    min(predicted_end, int(row["span_end"]))
                    - max(predicted_start, int(row["span_start"])),
                )
                > 0
            ]
            if overlapping:
                matched = max(
                    overlapping,
                    key=lambda row: (
                        min(predicted_end, int(row["span_end"]))
                        - max(predicted_start, int(row["span_start"])),
                        -abs(predicted_start - int(row["span_start"])),
                        -abs(predicted_end - int(row["span_end"])),
                    ),
                )
                mapping_reason = "best_overlap_with_gold_span"
        span_id = str(matched["span_id"]) if matched is not None else ""
        payload = {
            "model_id": str(error["model_id"]),
            "record_id": record_id,
            "dataset_source": str(error["dataset_source"]),
            "outcome": str(error["outcome"]),
            "gold_entity_type": str(error.get("gold_entity_type", "")),
            "stage2_entity_type": str(error.get("stage2_entity_type", "")),
            "stage4_entity_type": str(error.get("stage4_entity_type", "")),
            "gold_start": gold_start if gold_start is not None else "",
            "gold_end": gold_end if gold_end is not None else "",
            "stage2_start": (
                predicted_start if predicted_start is not None else ""
            ),
            "stage2_end": predicted_end if predicted_end is not None else "",
            "matched_span_id": span_id,
            "mapping_reason": mapping_reason,
            "text": str(error.get("text", "")),
        }
        for representation_id in sorted(assignments):
            payload[f"{representation_id}_cluster_id"] = (
                int(assignments[representation_id][int(matched["_row_index"])])
                if matched is not None
                else "unassigned"
            )
        mapped.append(payload)

    count: Counter[tuple[str, str, str, str]] = Counter()
    for row in mapped:
        for representation_id in sorted(assignments):
            cluster_value = row[f"{representation_id}_cluster_id"]
            count[
                (
                    row["model_id"],
                    row["outcome"],
                    representation_id,
                    str(cluster_value),
                )
            ] += 1
    for (model_id, outcome, representation_id, cluster_id), value in sorted(
        count.items()
    ):
        count_rows.append(
            {
                "model_id": model_id,
                "outcome": outcome,
                "representation_id": representation_id,
                "cluster_id": cluster_id,
                "count": int(value),
            }
        )
    return mapped, count_rows


def main() -> None:
    """Run the train-fit/Dev-transform clustering protocol and write audits."""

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
        raise ValueError("S3 predictions do not match Dev context rows")
    for index, row in enumerate(dev_rows):
        row["_row_index"] = index

    (
        tfidf_train,
        tfidf_dev,
        tfidf_metadata,
        tfidf_artifacts,
    ) = build_tfidf_train_dev(
        train_rows, dev_rows, seed=args.seed
    )
    medbert_train, medbert_train_meta = extract_full_context_embeddings(
        train_rows,
        model_path=args.medbert_path.resolve(),
        batch_size=args.embedding_batch_size,
    )
    medbert_dev, medbert_dev_meta = extract_full_context_embeddings(
        dev_rows,
        model_path=args.medbert_path.resolve(),
        batch_size=args.embedding_batch_size,
    )
    np.savez_compressed(
        output_dir / "rq2_train_dev_representations.npz",
        tfidf_train=tfidf_train,
        tfidf_dev=tfidf_dev,
        medbert_train=medbert_train.astype(np.float32),
        medbert_dev=medbert_dev.astype(np.float32),
    )

    representations = {
        "T1_tfidf_svd": (tfidf_train, tfidf_dev),
        "M1_medbert_full_context": (
            medbert_train.astype(np.float32),
            medbert_dev.astype(np.float32),
        ),
    }
    selection_rows: list[dict[str, Any]] = []
    selected_models: dict[str, Any] = {}
    selected_rows: dict[str, Mapping[str, Any]] = {}
    for representation_id, (train_matrix, _) in representations.items():
        candidates: list[dict[str, Any]] = []
        fitted: dict[int, Any] = {}
        for k in args.k_values:
            model, metrics = train_k_selection_metrics(
                train_matrix,
                k=int(k),
                seed=args.seed,
                stability_seeds=args.stability_seeds,
            )
            fitted[int(k)] = model
            candidates.append({"representation_id": representation_id, **metrics})
        selection_rows.extend(candidates)
        selected = max(
            candidates,
            key=lambda row: (
                float(row["silhouette_cosine"]),
                float(row["stability_mean_ari"]),
                -int(row["k"]),
            ),
        )
        selected_rows[representation_id] = selected
        selected_models[representation_id] = fitted[int(selected["k"])]

    artifact_paths = {
        "tfidf_vectorizer.joblib": tfidf_artifacts["vectorizer"],
        "tfidf_svd.joblib": tfidf_artifacts["svd"],
        "tfidf_kmeans.joblib": selected_models["T1_tfidf_svd"],
        "medbert_kmeans.joblib": selected_models["M1_medbert_full_context"],
    }
    model_hashes: dict[str, str] = {}
    for filename, model_object in artifact_paths.items():
        path = output_dir / filename
        joblib.dump(model_object, path)
        model_hashes[filename] = sha256_file(path)
    selected_k = {
        "selection_split": "train",
        "selection_rule": (
            "highest Train silhouette; Train stability ARI breaks ties; "
            "lower k breaks remaining ties"
        ),
        "representations": {
            representation_id: {
                "k": int(row["k"]),
                "artifact": (
                    "tfidf_kmeans.joblib"
                    if representation_id == "T1_tfidf_svd"
                    else "medbert_kmeans.joblib"
                ),
            }
            for representation_id, row in selected_rows.items()
        },
    }
    json_write(output_dir / "selected_k.json", selected_k)
    model_hashes["selected_k.json"] = sha256_file(
        output_dir / "selected_k.json"
    )

    dev_gold = [str(row["entity_type"]) for row in dev_rows]
    dev_metric_rows: list[dict[str, Any]] = []
    assignments: dict[str, np.ndarray] = {}
    for representation_id, (train_matrix, dev_matrix) in representations.items():
        selected = selected_rows[representation_id]
        dev_assignment, metrics = dev_metrics(
            train_matrix,
            dev_matrix,
            dev_gold,
            selected_models[representation_id],
            k=int(selected["k"]),
            seed=args.seed,
            stability_seeds=args.stability_seeds,
        )
        assignments[representation_id] = dev_assignment
        dev_metric_rows.append({"representation_id": representation_id, **metrics})

    mix_all: list[dict[str, Any]] = []
    keywords_all: list[dict[str, Any]] = []
    examples_all: list[dict[str, Any]] = []
    assignment_rows: list[dict[str, Any]] = []
    for representation_id, (_, dev_matrix) in representations.items():
        mix_rows, keyword_rows, example_rows = cluster_interpretation(
            dev_rows,
            dev_matrix,
            assignments[representation_id],
            selected_models[representation_id],
            representation_id=representation_id,
            stage3_predictions=stage3_predictions,
        )
        mix_all.extend(mix_rows)
        keywords_all.extend(keyword_rows)
        examples_all.extend(example_rows)
        for index, row in enumerate(dev_rows):
            assignment_rows.append(
                {
                    "representation_id": representation_id,
                    "span_id": str(row["span_id"]),
                    "record_id": str(row["record_id"]),
                    "dataset_source": str(row["dataset_source"]),
                    "entity_type": str(row["entity_type"]),
                    "cluster_id": int(assignments[representation_id][index]),
                }
            )

    error_rows = category_error_rows(
        dev_rows,
        assignments["T1_tfidf_svd"],
        assignments["M1_medbert_full_context"],
        stage3_predictions,
    )
    stage4_map, stage4_counts = map_stage4_errors_to_clusters(dev_rows, assignments)

    write_csv(output_dir / "rq2_k_selection_train.csv", selection_rows)
    write_csv(output_dir / "rq2_dev_metrics.csv", dev_metric_rows)
    write_csv(output_dir / "rq2_dev_cluster_assignments.csv", assignment_rows)
    write_csv(output_dir / "rq2_cluster_label_mix.csv", mix_all)
    write_csv(output_dir / "rq2_cluster_keywords.csv", keywords_all)
    write_csv(output_dir / "rq2_cluster_examples.csv", examples_all)
    write_csv(output_dir / "rq2_category_errors.csv", error_rows)
    write_csv(
        output_dir / "rq2_category_error_counts.csv",
        group_error_counts(error_rows),
    )
    if stage4_map:
        write_csv(output_dir / "stage4_error_cluster_map.csv", stage4_map)
        write_csv(
            output_dir / "stage4_error_cluster_counts.csv", stage4_counts
        )

    summary = {
        "artifact": "rq2-trainfit-dev-evaluate-context-clustering",
        "status": "completed",
        "split_protocol": "fit_on_train_assign_and_evaluate_on_dev",
        "test_opened": False,
        "train_context_rows": len(train_rows),
        "dev_context_rows": len(dev_rows),
        "label_status": LABEL_STATUS,
        "human_gold": False,
        "labels_used_as_clustering_features": False,
        "label_usage": "evaluation only after Dev assignments are frozen",
        "train_dev_disjoint": overlap_audit,
        "selection_rule": (
            "highest Train silhouette; Train stability ARI breaks ties; "
            "lower k breaks remaining ties"
        ),
        "selected_models": {
            representation_id: {
                "k": int(row["k"]),
                "train_silhouette_cosine": float(row["silhouette_cosine"]),
                "train_stability_mean_ari": float(row["stability_mean_ari"]),
                "dev_metrics": next(
                    metric
                    for metric in dev_metric_rows
                    if metric["representation_id"] == representation_id
                ),
            }
            for representation_id, row in selected_rows.items()
        },
        "tfidf_metadata": tfidf_metadata,
        "frozen_artifacts": {
            "selected_k_path": str((output_dir / "selected_k.json").resolve()),
            "sha256": model_hashes,
            "test_transform_only": True,
        },
        "medbert_metadata": {
            "train": medbert_train_meta,
            "dev": medbert_dev_meta,
        },
        "category_error_count": len(error_rows),
        "stage4_error_rows_mapped": len(stage4_map),
        "sha256": {
            "train_context": sha256_file(
                CONTEXT_ROOT / "train_span_context.jsonl"
            ),
            "dev_context": sha256_file(CONTEXT_ROOT / "dev_span_context.jsonl"),
        },
        "wall_clock_seconds": time.perf_counter() - started,
        "limitations": [
            "Clustering is descriptive and does not replace supervised RQ1.",
            "Silhouette values are geometry-specific and are not significance tests.",
            "Cluster names are post-hoc interpretations.",
            "Single-annotator manually verified labels; human_gold is false.",
            "No test split was opened.",
        ],
    }
    json_write(output_dir / "rq2_complete.json", summary)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "selected": {
                    key: {
                        "k": value["k"],
                        "train_silhouette": value["train_silhouette_cosine"],
                    }
                    for key, value in summary["selected_models"].items()
                },
                "dev_metrics": dev_metric_rows,
                "stage4_error_rows_mapped": len(stage4_map),
                "test_opened": False,
                "wall_clock_seconds": summary["wall_clock_seconds"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
