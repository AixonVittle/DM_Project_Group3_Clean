"""Derive BIO/context/linkage views and run preprocessing audits.

This script never changes the source sentence or the manual IPI labels. It
creates offset-safe character BIO, tokenizer-aligned BERT BIO, span context,
and IMCS dialogue-level disease metadata for later course experiments.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import xxhash
from tokenizers import Tokenizer


SPLITS = ("train", "dev", "test")
LABELS = ("AGE", "DURATION", "REL_TIME", "FAMILY", "OTHER_IPI")
LABEL_MAP = {"O": 0}
for label_index, label in enumerate(LABELS, start=1):
    LABEL_MAP[f"B-{label}"] = label_index * 2 - 1
    LABEL_MAP[f"I-{label}"] = label_index * 2
IGNORE_LABEL_ID = -100
DUPLICATE_SEMANTIC_REVIEW_FILENAME = "DUPLICATE_SEMANTIC_REVIEW.jsonl"
ALLOWED_DUPLICATE_REVIEW_DECISIONS = {
    "context_dependent_labels",
    "resolved_by_label_correction",
    "benign_o_template",
}

HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
GENDER_SPAN_RE = re.compile(r"[男女]")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            )
            handle.write("\n")


def load_duplicate_semantic_reviews(
    project_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load the completed duplicate safety review without changing raw labels."""

    path = (
        project_root
        / "04_audit_reports"
        / DUPLICATE_SEMANTIC_REVIEW_FILENAME
    )
    if not path.exists():
        raise FileNotFoundError(
            f"duplicate semantic review ledger not found: {path}"
        )

    rows = read_jsonl(path)
    by_id: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(rows, start=1):
        risk_id = row.get("risk_id")
        if not isinstance(risk_id, str) or not risk_id:
            raise ValueError(f"{path}:{line_number}: missing risk_id")
        if risk_id in by_id:
            raise ValueError(
                f"{path}:{line_number}: duplicate risk_id {risk_id}"
            )
        if row.get("review_status") != "resolved":
            raise ValueError(
                f"{path}:{line_number}: {risk_id} is not resolved"
            )
        if row.get("decision") not in ALLOWED_DUPLICATE_REVIEW_DECISIONS:
            raise ValueError(
                f"{path}:{line_number}: unsupported decision "
                f"{row.get('decision')!r}"
            )
        if row.get("retain_records") is not True:
            raise ValueError(
                f"{path}:{line_number}: duplicate review must retain records"
            )
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError(
                f"{path}:{line_number}: missing semantic review reason"
            )
        by_id[risk_id] = row

    return by_id, {
        "path": str(path.relative_to(project_root)),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "review_status": "all_entries_resolved",
    }


def percentile(values: list[int], fraction: float) -> int:
    """Return a nearest-rank percentile without assuming a distribution."""

    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * fraction))]


def clean_for_analysis(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" <URL> ", cleaned)
    cleaned = EMAIL_RE.sub(" <EMAIL> ", cleaned)
    chars: list[str] = []
    for char in cleaned:
        category = unicodedata.category(char)
        if category.startswith("C") or category in {"So", "Sk", "Cs"}:
            if char.isspace():
                chars.append(" ")
            continue
        chars.append(char)
    return WHITESPACE_RE.sub(" ", "".join(chars)).strip()


def normalize_duplicate_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    chars: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in {"Z", "P", "S", "C"}:
            continue
        chars.append(char)
    return "".join(chars)


def has_control_character(text: str) -> bool:
    return any(
        unicodedata.category(char).startswith("C") and not char.isspace()
        for char in text
    )


def character_bio(text: str, spans: list[dict[str, Any]]) -> list[str]:
    """Derive character BIO from reviewed half-open positive spans.

    Positive spans use ``[start, end)`` offsets. ``O`` is the complement of
    those reviewed spans, not a separately entered positive annotation.
    """

    labels = ["O"] * len(text)
    for span in spans:
        start = span["start"]
        end = span["end"]
        entity_type = span["entity_type"]
        labels[start] = f"B-{entity_type}"
        for index in range(start + 1, end):
            labels[index] = f"I-{entity_type}"
    return labels


def character_bio_ids(bio_labels: list[str]) -> list[int]:
    return [LABEL_MAP[label] for label in bio_labels]


def span_signature(spans: list[dict[str, Any]]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (span["entity_type"], normalize_duplicate_key(span["span_text"]))
        for span in spans
    )


def tokenize_record(
    tokenizer: Tokenizer,
    record: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Align character labels to tokenizer offsets and audit truncation.

    WordPiece labels are for transformer input; strict span evaluation remains
    in the original character coordinate system.
    """

    text = record["text"]
    spans = record["spans"]
    char_labels = character_bio(text, spans)
    encoding = tokenizer.encode(text)
    tokens = list(encoding.tokens)
    offsets = list(encoding.offsets)
    special_mask = list(encoding.special_tokens_mask)
    token_labels = ["O"] * len(tokens)
    ignored_boundary_tokens: dict[int, list[int]] = {}
    span_alignments: list[dict[str, Any]] = []
    exact_count = 0
    partial_count = 0
    missing_count = 0

    for span_index, span in enumerate(spans):
        start = span["start"]
        end = span["end"]
        entity_type = span["entity_type"]
        overlap_indices = [
            index
            for index, ((token_start, token_end), is_special) in enumerate(
                zip(offsets, special_mask)
            )
            if not is_special
            and token_end > token_start
            and token_start < end
            and token_end > start
        ]
        if not overlap_indices:
            missing_count += 1
            span_alignments.append(
                {
                    "span_index": span_index,
                    "entity_type": entity_type,
                    "span_text": span["span_text"],
                    "start": start,
                    "end": end,
                    "status": "missing_token_alignment",
                    "token_start": None,
                    "token_end": None,
                    "tokens": [],
                }
            )
            continue

        first = overlap_indices[0]
        token_labels[first] = f"B-{entity_type}"
        for index in overlap_indices[1:]:
            token_labels[index] = f"I-{entity_type}"

        overlap_offsets = [offsets[index] for index in overlap_indices]
        boundary_crossing = any(
            token_start < start or token_end > end
            for token_start, token_end in overlap_offsets
        )
        boundary_token_indices = [
            index
            for index in overlap_indices
            if offsets[index][0] < start or offsets[index][1] > end
        ]
        if boundary_token_indices:
            ignored_boundary_tokens[span_index] = boundary_token_indices
        covered_chars = [False] * max(0, end - start)
        for token_start, token_end in overlap_offsets:
            covered_start = max(start, token_start)
            covered_end = min(end, token_end)
            for char_index in range(covered_start, covered_end):
                covered_chars[char_index - start] = True
        fully_covered = all(
            covered or text[start + offset].isspace()
            for offset, covered in enumerate(covered_chars)
        )
        status = "exact" if fully_covered and not boundary_crossing else "partial"
        if status == "exact":
            exact_count += 1
        else:
            partial_count += 1
        span_alignments.append(
            {
                "span_index": span_index,
                "entity_type": entity_type,
                "span_text": span["span_text"],
                "start": start,
                "end": end,
                "status": status,
                "token_start": first,
                "token_end": overlap_indices[-1] + 1,
                "tokens": [tokens[index] for index in overlap_indices],
                "char_coverage_complete": fully_covered,
                "boundary_crossing": boundary_crossing,
                "boundary_crossing_token_indices": boundary_token_indices,
                "boundary_crossing_tokens": [
                    tokens[index] for index in boundary_token_indices
                ],
                "boundary_crossing_tokens_ignored": bool(boundary_token_indices),
                "subword_policy": (
                    "ignore boundary-crossing WordPiece token in token-loss; "
                    "character-level BIO remains authoritative"
                    if boundary_token_indices
                    else "exact_token_alignment"
                ),
                "fully_within_512": overlap_indices[-1] < 512,
            }
        )

    over_512 = len(tokens) > 512
    truncated_span_count = sum(
        alignment["status"] != "missing_token_alignment"
        and not alignment["fully_within_512"]
        for alignment in span_alignments
    )
    token_loss_mask = [
        0 if is_special else 1
        for is_special in special_mask
    ]
    for token_indices in ignored_boundary_tokens.values():
        for index in token_indices:
            token_loss_mask[index] = 0
    token_bio_ids = [
        LABEL_MAP[label] if token_loss_mask[index] else IGNORE_LABEL_ID
        for index, label in enumerate(token_labels)
    ]
    char_row = {
        "id": record["id"],
        "dialogue_id": record["dialogue_id"],
        "final_split": record["final_split"],
        "dataset_source": record["dataset_source"],
        "label_unit": "unicode_character",
        "text": text,
        "text_sha256": record["text_sha256"],
        "tokens": list(text),
        "bio_labels": char_labels,
        "bio_label_ids": character_bio_ids(char_labels),
        "O_label_is_derived_only": True,
        "manual_spans_contain_O_label": any(
            span["entity_type"] == "O" for span in spans
        ),
        "spans": spans,
        "offset_safe_for_raw_text": True,
        "label_status": record["label_status"],
        "human_gold": False,
    }
    token_row = {
        "id": record["id"],
        "dialogue_id": record["dialogue_id"],
        "final_split": record["final_split"],
        "dataset_source": record["dataset_source"],
        "tokenizer": "bert-base-chinese/tokenizer.json",
        "label_unit": "wordpiece_token",
        "text": text,
        "text_sha256": record["text_sha256"],
        "input_tokens": tokens,
        "input_token_offsets": offsets,
        "special_tokens_mask": special_mask,
        "bio_labels": token_labels,
        "bio_label_ids": token_bio_ids,
        "token_loss_mask": token_loss_mask,
        "ignored_boundary_token_count": sum(
            len(indices) for indices in ignored_boundary_tokens.values()
        ),
        "span_alignments": span_alignments,
        "input_length_with_special_tokens": len(tokens),
        "over_512": over_512,
        "truncated_span_count": truncated_span_count,
        "truncation_policy": "none; record must be checked before model input",
        "label_status": record["label_status"],
        "human_gold": False,
    }
    audit_row = {
        "id": record["id"],
        "final_split": record["final_split"],
        "dataset_source": record["dataset_source"],
        "input_length_with_special_tokens": len(tokens),
        "over_512": over_512,
        "span_count": len(spans),
        "exact_span_alignments": exact_count,
        "partial_span_alignments": partial_count,
        "ignored_boundary_tokens": sum(
            len(indices) for indices in ignored_boundary_tokens.values()
        ),
        "missing_span_alignments": missing_count,
        "truncated_span_count": truncated_span_count,
    }
    return char_row, token_row, audit_row


def load_raw_turn_context(project_root: Path) -> dict[str, dict[str, Any]]:
    context: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        path = project_root / "01_raw_inputs" / "IMCS21" / "dataset" / f"{split}.json"
        dialogues = read_json(path)
        for dialogue_id, dialogue in dialogues.items():
            turns = dialogue.get("dialogue", [])
            for turn_index, turn in enumerate(turns):
                record_id = f"{dialogue_id}:{turn.get('sentence_id', '')}"
                context[record_id] = {
                    "final_split": split,
                    "dialogue_id": str(dialogue_id),
                    "turn_index": turn_index,
                    "turns": turns,
                }

    remedi_path = project_root / "01_raw_inputs" / "ReMeDi" / "ReMeDi-base.json"
    remedi_dialogues = read_json(remedi_path)
    for dialogue in remedi_dialogues:
        dialogue_id = str(dialogue.get("dialogue", ""))
        turns = dialogue.get("information", [])
        for turn_index, turn in enumerate(turns):
            record_id = f"remedi:{dialogue_id}:{turn.get('turn', '')}"
            context[record_id] = {
                "dialogue_id": f"remedi:{dialogue_id}",
                "turn_index": turn_index,
                "turns": turns,
            }
    return context


def make_span_context(
    record: dict[str, Any],
    raw_context: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create a three-turn context view for clustering and error analysis.

    Entity labels are carried only for later evaluation; they are never used
    as clustering features.
    """

    metadata = raw_context.get(record["id"])
    rows: list[dict[str, Any]] = []
    for span_index, span in enumerate(record["spans"]):
        previous_turn = None
        next_turn = None
        if metadata is not None:
            turns = metadata["turns"]
            turn_index = metadata["turn_index"]
            if turn_index > 0:
                turn = turns[turn_index - 1]
                previous_turn = {
                    "speaker": turn.get("speaker", turn.get("role", "")),
                    "text": turn.get("sentence", ""),
                }
            if turn_index + 1 < len(turns):
                turn = turns[turn_index + 1]
                next_turn = {
                    "speaker": turn.get("speaker", turn.get("role", "")),
                    "text": turn.get("sentence", ""),
                }

        previous_clean = clean_for_analysis(previous_turn["text"]) if previous_turn else ""
        target_clean = clean_for_analysis(record["text"])
        next_clean = clean_for_analysis(next_turn["text"]) if next_turn else ""
        clustering_text = "\n".join(
            [
                f"[PREV] {previous_clean}" if previous_clean else "[PREV] <none>",
                f"[TARGET] {target_clean}",
                f"[NEXT] {next_clean}" if next_clean else "[NEXT] <none>",
            ]
        )
        rows.append(
            {
                "span_id": f"{record['id']}#{span_index}",
                "record_id": record["id"],
                "dialogue_id": record["dialogue_id"],
                "final_split": record["final_split"],
                "dataset_source": record["dataset_source"],
                "entity_type": span["entity_type"],
                "span_text": span["span_text"],
                "span_start": span["start"],
                "span_end": span["end"],
                "target_sentence": record["text"],
                "previous_turn": previous_turn,
                "next_turn": next_turn,
                "clustering_text_clean": clustering_text,
                "label_usage": "evaluation_only_not_clustering_feature",
                "text_view_type": "non_offset_preserving_analysis_text",
                "label_status": record["label_status"],
                "human_gold": False,
            }
        )
    return rows


def build_normalized_duplicates(
    records: list[dict[str, Any]],
    semantic_reviews: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Group normalized duplicates without deleting source records.

    A cross-split group with inconsistent span signatures requires a recorded
    semantic review; the review changes audit metadata, not raw text or labels.
    """

    groups_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups_by_key[normalize_duplicate_key(record["text"])].append(record)

    groups: list[dict[str, Any]] = []
    within_count = 0
    cross_count = 0
    affected_within: set[str] = set()
    affected_cross: set[str] = set()
    for group_index, (key, members) in enumerate(
        sorted(groups_by_key.items()), start=1
    ):
        if len(members) < 2:
            continue
        splits = sorted({member["final_split"] for member in members})
        cross_split = len(splits) > 1
        signatures = {span_signature(member["spans"]) for member in members}
        signature_consistent = len(signatures) == 1
        semantic_review_required = cross_split and not signature_consistent
        review = (
            semantic_reviews.get(f"ND{group_index:05d}")
            if cross_split
            else None
        )
        review_required = semantic_review_required and review is None
        if cross_split:
            cross_count += 1
            affected_cross.update(member["id"] for member in members)
        else:
            within_count += 1
            affected_within.update(member["id"] for member in members)
        groups.append(
            {
                "normalized_group_id": f"ND{group_index:05d}",
                "normalized_key": key,
                "record_count": len(members),
                "splits": splits,
                "sources": sorted({member["dataset_source"] for member in members}),
                "cross_split": cross_split,
                "span_signature_consistent": signature_consistent,
                "semantic_review_required": semantic_review_required,
                "review_required": review_required,
                "semantic_review_status": (
                    "resolved_by_semantic_review"
                    if review is not None
                    else (
                        "unresolved_label_conflict"
                        if review_required
                        else "resolved_no_label_conflict"
                    )
                ),
                "semantic_review_decision": (
                    review.get("decision") if review is not None else None
                ),
                "semantic_review_reason": (
                    review.get("reason") if review is not None else None
                ),
                "duplicate_policy": (
                    "retain_and_group_for_duplicate_robust_evaluation"
                ),
                "records": [
                    {
                        "id": member["id"],
                        "dialogue_id": member["dialogue_id"],
                        "final_split": member["final_split"],
                        "dataset_source": member["dataset_source"],
                        "text": member["text"],
                        "spans": member["spans"],
                    }
                    for member in members
                ],
            }
        )

    audit = {
        "normalization": (
            "NFKC + casefold + remove Unicode whitespace/punctuation/symbol/control"
        ),
        "within_split_groups": within_count,
        "within_split_affected_records": len(affected_within),
        "cross_split_groups": cross_count,
        "cross_split_affected_records": len(affected_cross),
        "cross_split_groups_with_inconsistent_span_signature": sum(
            group["cross_split"]
            and not group["span_signature_consistent"]
            for group in groups
        ),
        "resolved_cross_split_groups": sum(
            group["cross_split"] and not group["review_required"]
            for group in groups
        ),
        "cross_split_groups_resolved_by_semantic_review": sum(
            group["cross_split"]
            and group["semantic_review_status"]
            == "resolved_by_semantic_review"
            for group in groups
        ),
        "unresolved_cross_split_groups": sum(
            group["cross_split"] and group["review_required"]
            for group in groups
        ),
        "non_destructive_policy": (
            "Retain all records and expose stable duplicate groups for "
            "group-aware/duplicate-robust evaluation. Do not delete "
            "normalized or near duplicates automatically."
        ),
    }
    return groups, audit


def build_duplicate_assignments(
    normalized_groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Expose one stable normalized-duplicate assignment per affected record."""

    rows: list[dict[str, Any]] = []
    for group in normalized_groups:
        for member in group["records"]:
            rows.append(
                {
                    "record_id": member["id"],
                    "dialogue_id": member["dialogue_id"],
                    "final_split": member["final_split"],
                    "dataset_source": member["dataset_source"],
                    "normalized_group_id": group["normalized_group_id"],
                    "normalized_group_size": group["record_count"],
                    "splits": group["splits"],
                    "cross_split": group["cross_split"],
                    "span_signature_consistent": group[
                        "span_signature_consistent"
                    ],
                    "semantic_review_status": group["semantic_review_status"],
                    "duplicate_policy": group["duplicate_policy"],
                }
            )
    return sorted(rows, key=lambda row: row["record_id"])


def char_shingles(text: str) -> set[str]:
    """Return character shingles used by the near-duplicate MinHash audit."""

    if not text:
        return set()
    size = 3 if len(text) >= 3 else len(text)
    return {text[index : index + size] for index in range(len(text) - size + 1)}


def minhash_signature(shingles: set[str], permutations: int = 64) -> tuple[int, ...]:
    """Compute a fixed-length MinHash signature for a shingle set."""

    if not shingles:
        return tuple([0] * permutations)
    output: list[int] = []
    for seed in range(permutations):
        output.append(
            min(
                xxhash.xxh64(shingle.encode("utf-8"), seed=seed).intdigest()
                for shingle in shingles
            )
        )
    return tuple(output)


def build_near_duplicates(
    records: list[dict[str, Any]],
    semantic_reviews: dict[str, dict[str, Any]],
    *,
    threshold: float = 0.85,
    max_bucket_size: int = 100,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a non-destructive near-duplicate review queue with LSH bands."""

    unique: dict[str, dict[str, Any]] = {}
    for record in records:
        key = normalize_duplicate_key(record["text"])
        if not key:
            continue
        item = unique.setdefault(
            key,
            {
                "shingles": char_shingles(key),
                "records": [],
            },
        )
        item["records"].append(record)

    keys = sorted(unique)
    signatures: dict[str, tuple[int, ...]] = {}
    for key in keys:
        signatures[key] = minhash_signature(unique[key]["shingles"])

    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
    permutations = 64
    rows_per_band = 4
    band_count = permutations // rows_per_band
    for key in keys:
        signature = signatures[key]
        for band_index in range(band_count):
            offset = band_index * rows_per_band
            bucket_key = (
                band_index,
                signature[offset : offset + rows_per_band],
            )
            buckets[bucket_key].append(key)

    candidate_pairs: set[tuple[str, str]] = set()
    skipped_buckets = 0
    for members in buckets.values():
        if len(members) < 2:
            continue
        if len(members) > max_bucket_size:
            skipped_buckets += 1
            continue
        ordered = sorted(members)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                candidate_pairs.add((left, right))

    rows: list[dict[str, Any]] = []
    within_count = 0
    cross_count = 0
    for left, right in sorted(candidate_pairs):
        left_length = len(left)
        right_length = len(right)
        if min(left_length, right_length) / max(left_length, right_length) < 0.60:
            continue
        left_shingles = unique[left]["shingles"]
        right_shingles = unique[right]["shingles"]
        union = left_shingles | right_shingles
        if not union:
            continue
        similarity = len(left_shingles & right_shingles) / len(union)
        if similarity < threshold:
            continue
        left_records = unique[left]["records"]
        right_records = unique[right]["records"]
        left_splits = {row["final_split"] for row in left_records}
        right_splits = {row["final_split"] for row in right_records}
        cross_split = bool(
            (left_splits | right_splits) - (left_splits & right_splits)
        )
        if cross_split:
            cross_count += 1
        else:
            within_count += 1
        rows.append(
            {
                "left_normalized_text": left,
                "right_normalized_text": right,
                "jaccard_similarity": round(similarity, 6),
                "cross_split": cross_split,
                "left_splits": sorted(left_splits),
                "right_splits": sorted(right_splits),
                "left_records": [
                    {
                        "id": row["id"],
                        "dialogue_id": row["dialogue_id"],
                        "final_split": row["final_split"],
                        "dataset_source": row["dataset_source"],
                    }
                    for row in left_records
                ],
                "right_records": [
                    {
                        "id": row["id"],
                        "dialogue_id": row["dialogue_id"],
                        "final_split": row["final_split"],
                        "dataset_source": row["dataset_source"],
                    }
                    for row in right_records
                ],
                "semantic_review_required": cross_split,
                "review_required": cross_split,
                "semantic_review_status": (
                    "unresolved_review_required"
                    if cross_split
                    else "not_required_within_split"
                ),
                "semantic_review_decision": None,
                "semantic_review_reason": None,
            }
        )

    resolved_by_semantic_review = 0
    for pair_index, row in enumerate(rows, start=1):
        risk_id = f"NN{pair_index:06d}"
        row["near_duplicate_id"] = risk_id
        if not row["cross_split"]:
            continue
        review = semantic_reviews.get(risk_id)
        if review is None:
            continue
        row["review_required"] = False
        row["semantic_review_status"] = "resolved_by_semantic_review"
        row["semantic_review_decision"] = review["decision"]
        row["semantic_review_reason"] = review["reason"]
        resolved_by_semantic_review += 1

    audit = {
        "method": "64-permutation MinHash + 16x4 LSH bands + exact Jaccard",
        "character_shingle_size": "3 (2 or 1 for very short text)",
        "jaccard_threshold": threshold,
        "unique_normalized_texts": len(keys),
        "candidate_pairs_after_lsh": len(candidate_pairs),
        "near_duplicate_pairs": len(rows),
        "within_split_pairs": within_count,
        "cross_split_pairs": cross_count,
        "cross_split_pairs_resolved_by_semantic_review": (
            resolved_by_semantic_review
        ),
        "unresolved_cross_split_pairs": sum(
            row["review_required"] for row in rows
        ),
        "lsh_buckets_skipped_for_size": skipped_buckets,
        "maximum_lsh_bucket_size": max_bucket_size,
    }
    return rows, audit


def build_linkage_metadata(
    project_root: Path,
    imcs_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect IMCS dialogue metadata for the evaluation-only linkage study.

    Diagnosis fields are targets for ranking evaluation only. They must never
    become classifier, clustering, or linkage-attack scoring inputs.
    """

    grouped_records: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in imcs_records:
        grouped_records[(record["final_split"], record["dialogue_id"])].append(record)

    raw_by_split: dict[str, dict[str, Any]] = {}
    for split in SPLITS:
        path = project_root / "01_raw_inputs" / "IMCS21" / "dataset" / f"{split}.json"
        raw_by_split[split] = read_json(path)

    rows: list[dict[str, Any]] = []
    missing_diagnosis = 0
    for (split, dialogue_id), records in sorted(grouped_records.items()):
        raw = raw_by_split[split].get(dialogue_id)
        if raw is None:
            raise ValueError(f"processed IMCS dialogue missing from raw data: {dialogue_id}")
        diagnosis = raw.get("diagnosis")
        if not diagnosis:
            missing_diagnosis += 1
        report_diagnoses: list[str] = []
        for report in raw.get("report", []):
            value = report.get("诊断")
            if value and value not in report_diagnoses:
                report_diagnoses.append(value)
        rows.append(
            {
                "linkage_id": f"{split}:{dialogue_id}",
                "dialogue_id": dialogue_id,
                "final_split": split,
                "original_split": split,
                "dataset_source": "IMCS21",
                "diagnosis": diagnosis,
                "report_diagnoses": report_diagnoses,
                "self_report": raw.get("self_report"),
                "explicit_info": raw.get("explicit_info", {}),
                "reviewed_patient_record_ids": sorted(
                    record["id"] for record in records
                ),
                "reviewed_patient_record_count": len(records),
                "reviewed_patient_text_count": sum(
                    bool(record["text"]) for record in records
                ),
                "model_feature_policy": (
                    "diagnosis/report_diagnoses/self_report are evaluation "
                    "metadata only and must never be classifier, clustering, "
                    "or linkage-attack scoring inputs"
                ),
                "disease_label_is_target_only": True,
                "label_status": records[0]["label_status"],
                "human_gold": False,
            }
        )
    audit = {
        "dialogues": len(rows),
        "dialogues_with_primary_diagnosis": len(rows) - missing_diagnosis,
        "dialogues_missing_primary_diagnosis": missing_diagnosis,
        "reviewed_patient_records": len(imcs_records),
        "disease_fields_are_never_model_inputs": True,
    }
    return rows, audit


def length_bucket(char_count: int) -> str:
    if char_count <= 5:
        return "<=5"
    if char_count <= 10:
        return "6-10"
    if char_count <= 20:
        return "11-20"
    if char_count <= 50:
        return "21-50"
    return ">50"


def build_stratified_audits(
    records: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    source_label_counts: Counter[tuple[str, str, str]] = Counter()
    source_label_records: defaultdict[tuple[str, str, str], set[str]] = defaultdict(set)
    buckets: defaultdict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {
            "records": 0,
            "positive_records": 0,
            "spans": 0,
            "o_chars": 0,
            "non_o_chars": 0,
        }
    )
    split_text_quality: dict[str, dict[str, Any]] = {}
    o_chars_by_split: Counter[str] = Counter()
    non_o_chars_by_split: Counter[str] = Counter()

    for split in SPLITS:
        split_records = [row for row in records if row["final_split"] == split]
        control_records = 0
        empty_clean = 0
        suffix_records = 0
        suffix_gender_records = 0
        suffix_gender_ipi_spans = 0
        clean_hashes: defaultdict[str, list[str]] = defaultdict(list)
        for record in split_records:
            if has_control_character(record["text"]):
                control_records += 1
            cleaned = clean_for_analysis(record["text"])
            if not cleaned:
                empty_clean += 1
            clean_hashes[sha256_text(cleaned)].append(record["id"])
            if record.get("is_remedi_demographic_suffix"):
                suffix_records += 1
                if any(
                    GENDER_SPAN_RE.search(span["span_text"])
                    for span in record["spans"]
                ):
                    suffix_gender_records += 1
                suffix_gender_ipi_spans += sum(
                    bool(GENDER_SPAN_RE.search(span["span_text"]))
                    for span in record["spans"]
                )
            for span in record["spans"]:
                source_label_counts[
                    (split, record["dataset_source"], span["entity_type"])
                ] += 1
                source_label_records[
                    (split, record["dataset_source"], span["entity_type"])
                ].add(record["id"])
            bucket = length_bucket(len(record["text"]))
            bucket_row = buckets[(split, record["dataset_source"], bucket)]
            bucket_row["records"] += 1
            bucket_row["positive_records"] += bool(record["spans"])
            bucket_row["spans"] += len(record["spans"])
            span_chars = sum(
                span["end"] - span["start"] for span in record["spans"]
            )
            bucket_row["non_o_chars"] += span_chars
            bucket_row["o_chars"] += len(record["text"]) - span_chars
            non_o_chars_by_split[split] += span_chars
            o_chars_by_split[split] += len(record["text"]) - span_chars
        duplicate_groups = sum(len(ids) > 1 for ids in clean_hashes.values())
        duplicate_records = sum(
            len(ids) for ids in clean_hashes.values() if len(ids) > 1
        )
        total_chars = o_chars_by_split[split] + non_o_chars_by_split[split]
        split_text_quality[split] = {
            "records": len(split_records),
            "control_character_records": control_records,
            "empty_text_clean_records": empty_clean,
            "text_clean_duplicate_groups": duplicate_groups,
            "text_clean_duplicate_records": duplicate_records,
            "remedi_demographic_suffix_records": suffix_records,
            "remedi_demographic_suffix_with_gender_span_records": suffix_gender_records,
            "remedi_demographic_suffix_gender_ipi_spans": suffix_gender_ipi_spans,
            "o_character_count": o_chars_by_split[split],
            "non_o_character_count": non_o_chars_by_split[split],
            "o_character_ratio": (
                round(o_chars_by_split[split] / total_chars, 6)
                if total_chars
                else None
            ),
            "non_o_character_ratio": (
                round(non_o_chars_by_split[split] / total_chars, 6)
                if total_chars
                else None
            ),
        }

    source_rows: list[dict[str, Any]] = []
    for (split, source, label), span_count in sorted(source_label_counts.items()):
        source_rows.append(
            {
                "split": split,
                "dataset_source": source,
                "entity_type": label,
                "span_count": span_count,
                "record_count_with_label": len(
                    source_label_records[(split, source, label)]
                ),
            }
        )
    bucket_rows: list[dict[str, Any]] = []
    for (split, source, bucket), values in sorted(buckets.items()):
        total_chars = values["o_chars"] + values["non_o_chars"]
        bucket_rows.append(
            {
                "split": split,
                "dataset_source": source,
                "length_bucket": bucket,
                "records": values["records"],
                "positive_records": values["positive_records"],
                "spans": values["spans"],
                "o_chars": values["o_chars"],
                "non_o_chars": values["non_o_chars"],
                "o_character_ratio": (
                    round(values["o_chars"] / total_chars, 6)
                    if total_chars
                    else None
                ),
            }
        )
    return {"by_split": split_text_quality}, source_rows, bucket_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def relative_output(
    project_root: Path,
    path: Path,
) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(project_root)),
        "absolute_path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def main() -> None:
    """Run preprocessing derivation and write offset/tokenizer audit artifacts."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    tokenizer_path = (
        args.tokenizer_json.resolve()
        if args.tokenizer_json
        else project_root.parent / "models" / "bert-base-chinese" / "tokenizer.json"
    )
    medbert_vocab = (
        project_root.parent / "models" / "medbert-base-wwm-chinese" / "vocab.txt"
    )
    bert_vocab = project_root.parent / "models" / "bert-base-chinese" / "vocab.txt"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found: {tokenizer_path}")
    if medbert_vocab.exists() and bert_vocab.exists():
        vocab_hashes_match = sha256_file(medbert_vocab) == sha256_file(bert_vocab)
    else:
        vocab_hashes_match = False
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    records: list[dict[str, Any]] = []
    by_split: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = project_root / "02_processed_data" / f"{split}.jsonl"
        split_records = read_jsonl(path)
        for record in split_records:
            if record.get("final_split") != split:
                raise ValueError(f"{record['id']}: final_split mismatch")
            if record.get("split") != split:
                raise ValueError(f"{record['id']}: split alias mismatch")
        by_split[split] = split_records
        records.extend(split_records)

    bio_dir = project_root / "05_experiments" / "derived_bio"
    context_dir = project_root / "05_experiments" / "derived_context"
    linkage_dir = project_root / "05_experiments" / "derived_linkage"
    report_dir = project_root / "04_audit_reports"
    raw_context = load_raw_turn_context(project_root)

    tokenizer_summary: dict[str, Any] = {}
    output_paths: dict[str, Any] = {}
    for split in SPLITS:
        char_rows: list[dict[str, Any]] = []
        token_rows: list[dict[str, Any]] = []
        audit_rows: list[dict[str, Any]] = []
        context_rows: list[dict[str, Any]] = []
        for record in by_split[split]:
            char_row, token_row, audit_row = tokenize_record(tokenizer, record)
            char_rows.append(char_row)
            token_rows.append(token_row)
            audit_rows.append(audit_row)
            context_rows.extend(make_span_context(record, raw_context))

        char_path = bio_dir / f"{split}_char_bio.jsonl"
        token_path = bio_dir / f"{split}_bert_bio.jsonl"
        context_path = context_dir / f"{split}_span_context.jsonl"
        write_jsonl(char_path, char_rows)
        write_jsonl(token_path, token_rows)
        write_jsonl(context_path, context_rows)
        output_paths[f"char_bio_{split}"] = relative_output(project_root, char_path)
        output_paths[f"bert_bio_{split}"] = relative_output(project_root, token_path)
        output_paths[f"span_context_{split}"] = relative_output(
            project_root, context_path
        )

        lengths = [
            row["input_length_with_special_tokens"] for row in audit_rows
        ]
        tokenizer_summary[split] = {
            "records": len(audit_rows),
            "char_bio_rows": len(char_rows),
            "bert_bio_rows": len(token_rows),
            "span_context_rows": len(context_rows),
            "input_length_with_special_tokens": {
                "min": min(lengths) if lengths else 0,
                "p50": percentile(lengths, 0.50),
                "p90": percentile(lengths, 0.90),
                "p99": percentile(lengths, 0.99),
                "max": max(lengths) if lengths else 0,
            },
            "over_512_records": sum(row["over_512"] for row in audit_rows),
            "over_512_rate": round(
                sum(row["over_512"] for row in audit_rows) / len(audit_rows),
                8,
            ),
            "spans": sum(row["span_count"] for row in audit_rows),
            "exact_span_alignments": sum(
                row["exact_span_alignments"] for row in audit_rows
            ),
            "partial_span_alignments": sum(
                row["partial_span_alignments"] for row in audit_rows
            ),
            "ignored_boundary_tokens": sum(
                row["ignored_boundary_tokens"] for row in audit_rows
            ),
            "missing_span_alignments": sum(
                row["missing_span_alignments"] for row in audit_rows
            ),
            "truncated_span_count": sum(
                row["truncated_span_count"] for row in audit_rows
            ),
        }

    write_json(
        bio_dir / "label_map.json",
        {
            "labels": list(LABEL_MAP),
            "label_ids": LABEL_MAP,
            "ignore_label_id": IGNORE_LABEL_ID,
            "bio_scheme": "O / B-<TYPE> / I-<TYPE>",
            "special_tokens_use_O": False,
            "special_token_label_id": IGNORE_LABEL_ID,
            "special_token_loss_mask": 0,
            "boundary_crossing_tokens_use_ignore_label_id": True,
            "o_label_source": (
                "derived automatically as the complement of reviewed positive "
                "spans; O is not manually stored in the span sidecar. An empty "
                "reviewed spans list means that the sentence has been verified "
                "to contain no IPI and all of its characters receive O."
            ),
            "unreviewed_records_policy": (
                "excluded from BIO supervision; never assign O by default"
            ),
            "label_status": "single_annotator_manually_verified_labels",
            "human_gold": False,
        },
    )
    output_paths["label_map"] = relative_output(
        project_root, bio_dir / "label_map.json"
    )

    tokenizer_audit = {
        "artifact": "tokenizer-and-span-alignment-audit",
        "tokenizer": {
            "name": "bert-base-chinese WordPiece",
            "tokenizer_json": str(tokenizer_path),
            "tokenizer_json_sha256": sha256_file(tokenizer_path),
            "vocab_size": tokenizer.get_vocab_size(),
            "medbert_vocab_path": str(medbert_vocab),
            "bert_vocab_path": str(bert_vocab),
            "medbert_and_bert_vocab_sha256_match": vocab_hashes_match,
            "max_model_length": 512,
            "special_tokens": ["[CLS]", "[SEP]"],
            "why_shared_tokenizer": (
                "MedBERT local directory does not include tokenizer.json; its "
                "vocab.txt is byte-identical to bert-base-chinese vocab.txt"
            ),
        },
        "alignment_definition": (
            "exact means every non-whitespace character in the span is covered "
            "and no WordPiece token crosses a span boundary; partial means a "
            "coverage or boundary problem that must be handled explicitly"
        ),
        "token_loss_policy": {
            "special_tokens": "loss_mask=0 and label_id=-100",
            "boundary_crossing_wordpiece": (
                "loss_mask=0 and label_id=-100; character offsets and human "
                "span boundaries remain authoritative"
            ),
            "non_ignored_tokens": "label_id from bio_labels and loss_mask=1",
        },
        "by_split": tokenizer_summary,
        "totals": {
            key: sum(tokenizer_summary[split][key] for split in SPLITS)
            for key in (
                "records",
                "char_bio_rows",
                "bert_bio_rows",
                "span_context_rows",
                "over_512_records",
                "spans",
                "exact_span_alignments",
                "partial_span_alignments",
                "ignored_boundary_tokens",
                "missing_span_alignments",
                "truncated_span_count",
            )
        },
    }
    write_json(report_dir / "TOKENIZER_ALIGNMENT_AUDIT.json", tokenizer_audit)
    output_paths["tokenizer_alignment_audit"] = relative_output(
        project_root, report_dir / "TOKENIZER_ALIGNMENT_AUDIT.json"
    )

    semantic_reviews, semantic_review_audit = load_duplicate_semantic_reviews(
        project_root
    )

    normalized_groups, normalized_audit = build_normalized_duplicates(
        records,
        semantic_reviews,
    )
    normalized_path = report_dir / "NORMALIZED_DUPLICATES.jsonl"
    write_jsonl(normalized_path, normalized_groups)
    output_paths["normalized_duplicates"] = relative_output(
        project_root, normalized_path
    )

    near_duplicates, near_audit = build_near_duplicates(
        records,
        semantic_reviews,
    )
    near_path = report_dir / "NEAR_DUPLICATES.jsonl"
    write_jsonl(near_path, near_duplicates)
    output_paths["near_duplicates"] = relative_output(project_root, near_path)

    duplicate_assignments = build_duplicate_assignments(normalized_groups)
    assignments_path = report_dir / "DUPLICATE_ASSIGNMENTS.jsonl"
    write_jsonl(assignments_path, duplicate_assignments)
    output_paths["duplicate_assignments"] = relative_output(
        project_root, assignments_path
    )

    expected_review_ids = {
        group["normalized_group_id"]
        for group in normalized_groups
        if group["cross_split"] and group["semantic_review_required"]
    }
    expected_review_ids.update(
        pair["near_duplicate_id"]
        for pair in near_duplicates
        if pair["cross_split"]
    )
    known_review_ids = {
        group["normalized_group_id"]
        for group in normalized_groups
        if group["cross_split"]
    }
    known_review_ids.update(
        pair["near_duplicate_id"]
        for pair in near_duplicates
        if pair["cross_split"]
    )
    provided_review_ids = set(semantic_reviews)
    missing_review_ids = sorted(expected_review_ids - provided_review_ids)
    unknown_review_ids = sorted(provided_review_ids - known_review_ids)
    historical_review_ids = sorted(
        provided_review_ids - expected_review_ids
    )
    unresolved_review_ids = sorted(
        {
            group["normalized_group_id"]
            for group in normalized_groups
            if group["review_required"]
        }
        | {
            pair["near_duplicate_id"]
            for pair in near_duplicates
            if pair["review_required"]
        }
    )
    if missing_review_ids or unknown_review_ids or unresolved_review_ids:
        raise ValueError(
            "duplicate semantic review ledger is not closed over the current "
            f"review queue: missing={missing_review_ids[:20]}, "
            f"unknown={unknown_review_ids[:20]}, "
            f"unresolved={unresolved_review_ids[:20]}"
        )
    semantic_review_audit.update(
        {
            "expected_risk_items": len(expected_review_ids),
            "provided_risk_items": len(provided_review_ids),
            "all_expected_risk_items_resolved": True,
            "missing_risk_ids": missing_review_ids,
            "unknown_ledger_ids": unknown_review_ids,
            "historical_completed_review_ids": historical_review_ids,
            "historical_review_policy": (
                "Completed adjudications remain in the immutable review ledger "
                "even when a later label correction makes the original span "
                "signature conflict disappear."
            ),
            "unresolved_risk_ids": unresolved_review_ids,
        }
    )

    review_queue: list[dict[str, Any]] = []
    for group in normalized_groups:
        if group["cross_split"]:
            review_queue.append(
                {
                    "risk_type": "cross_split_normalized_duplicate",
                    "risk_id": group["normalized_group_id"],
                    "semantic_review_required": group[
                        "semantic_review_required"
                    ],
                    "review_required": group["review_required"],
                    "semantic_review_status": group["semantic_review_status"],
                    "semantic_review_decision": group[
                        "semantic_review_decision"
                    ],
                    "span_signature_consistent": group["span_signature_consistent"],
                    "splits": group["splits"],
                    "record_ids": [row["id"] for row in group["records"]],
                    "normalized_key": group["normalized_key"],
                }
            )
    for pair in near_duplicates:
        if pair["cross_split"]:
            review_queue.append(
                {
                    "risk_type": "cross_split_near_duplicate",
                    "risk_id": pair["near_duplicate_id"],
                    "semantic_review_required": pair[
                        "semantic_review_required"
                    ],
                    "review_required": pair["review_required"],
                    "semantic_review_status": pair["semantic_review_status"],
                    "semantic_review_decision": pair[
                        "semantic_review_decision"
                    ],
                    "jaccard_similarity": pair["jaccard_similarity"],
                    "left_splits": pair["left_splits"],
                    "right_splits": pair["right_splits"],
                    "left_record_ids": [
                        row["id"] for row in pair["left_records"]
                    ],
                    "right_record_ids": [
                        row["id"] for row in pair["right_records"]
                    ],
                }
            )
    review_queue_path = report_dir / "DUPLICATE_REVIEW_QUEUE.jsonl"
    write_jsonl(review_queue_path, review_queue)
    output_paths["duplicate_review_queue"] = relative_output(
        project_root, review_queue_path
    )

    duplicate_audit = {
        "artifact": "normalized-and-near-duplicate-audit",
        "exact_raw_text_overlap": read_json(
            project_root / "02_processed_data" / "manifest.json"
        )["overlap"],
        "semantic_review": semantic_review_audit,
        "normalized_duplicates": normalized_audit,
        "near_duplicates": near_audit,
        "resolved_cross_split_groups": normalized_audit[
            "resolved_cross_split_groups"
        ],
        "unresolved_cross_split_groups": normalized_audit[
            "unresolved_cross_split_groups"
        ],
        "resolved_cross_split_pairs": (
            near_audit["cross_split_pairs"]
            - near_audit["unresolved_cross_split_pairs"]
        ),
        "unresolved_cross_split_pairs": near_audit[
            "unresolved_cross_split_pairs"
        ],
        "unresolved_duplicate_review_items": (
            normalized_audit["unresolved_cross_split_groups"]
            + near_audit["unresolved_cross_split_pairs"]
        ),
        "duplicate_policy": {
            "model_training": (
                "do not delete normalized or near duplicates without manual review"
            ),
            "test_freeze": (
                "cross-split duplicate risks are logged and must be resolved "
                "before final test reporting"
            ),
            "exact_duplicates": (
                "preprocess.py keeps test over dev over train and logs drops"
            ),
        },
    }
    write_json(report_dir / "DUPLICATE_AUDIT.json", duplicate_audit)
    output_paths["duplicate_audit"] = relative_output(
        project_root, report_dir / "DUPLICATE_AUDIT.json"
    )

    imcs_records = [row for row in records if row["dataset_source"] == "IMCS21"]
    linkage_rows, linkage_audit = build_linkage_metadata(project_root, imcs_records)
    linkage_path = linkage_dir / "imcs_dialogue_metadata.jsonl"
    write_jsonl(linkage_path, linkage_rows)
    write_json(
        linkage_dir / "manifest.json",
        {
            "artifact": "imcs-dialogue-linkage-metadata",
            "audit": linkage_audit,
            "output": relative_output(project_root, linkage_path),
            "feature_leakage_guard": (
                "diagnosis and report diagnoses are evaluation-only fields"
            ),
        },
    )
    output_paths["imcs_dialogue_metadata"] = relative_output(
        project_root, linkage_path
    )
    output_paths["imcs_linkage_manifest"] = relative_output(
        project_root, linkage_dir / "manifest.json"
    )

    text_quality, source_rows, bucket_rows = build_stratified_audits(records)
    write_json(report_dir / "TEXT_QUALITY_AND_STRATIFICATION.json", text_quality)
    source_csv = report_dir / "SOURCE_LABEL_STRATIFICATION.csv"
    bucket_csv = report_dir / "LENGTH_BUCKET_STRATIFICATION.csv"
    write_csv(source_csv, source_rows)
    write_csv(bucket_csv, bucket_rows)
    output_paths["text_quality_and_stratification"] = relative_output(
        project_root, report_dir / "TEXT_QUALITY_AND_STRATIFICATION.json"
    )
    output_paths["source_label_stratification"] = relative_output(
        project_root, source_csv
    )
    output_paths["length_bucket_stratification"] = relative_output(
        project_root, bucket_csv
    )

    context_manifest_path = context_dir / "manifest.json"
    write_json(
        context_manifest_path,
        {
            "artifact": "span-context-derived-view",
            "unit": "one row per reviewed IPI span",
            "rows": sum(
                tokenizer_summary[split]["span_context_rows"] for split in SPLITS
            ),
            "fields": {
                "clustering_text_clean": (
                    "previous turn + target sentence + next turn; non-offset view"
                ),
                "entity_type": "evaluation-only cluster label",
            },
            "warning": (
                "do not use entity_type as a clustering input feature"
            ),
            "outputs": {
                split: output_paths[f"span_context_{split}"]
                for split in SPLITS
            },
        },
    )
    output_paths["span_context_manifest"] = relative_output(
        project_root, context_manifest_path
    )

    audit_path = report_dir / "PREPROCESSING_AUDIT.json"
    audit = read_json(audit_path)
    audit["extended_audit"] = {
        "tokenizer_alignment": tokenizer_audit,
        "normalized_near_duplicates": duplicate_audit,
        "text_quality_and_stratification": text_quality,
        "imcs_linkage_metadata": linkage_audit,
    }
    audit["derived_outputs"] = output_paths
    audit["audit"].update(
        {
            "character_bio_derived": True,
            "wordpiece_bio_derived": True,
            "tokenizer_512_alignment_audit_complete": True,
            "normalized_duplicate_audit_complete": True,
            "near_duplicate_audit_complete": True,
            "unresolved_duplicate_review_items": duplicate_audit[
                "unresolved_duplicate_review_items"
            ],
            "span_context_derived": True,
            "imcs_linkage_metadata_derived": True,
            "provenance_documented": False,
            "data_dictionary_documented": False,
        }
    )
    audit["course_readiness"] = {
        "data_preprocessing_ready": True,
        "classification_data_ready": True,
        "clustering_data_ready": True,
        "link_analysis_metadata_ready": True,
        "selected_techniques": [
            "Classification",
            "Clustering",
            "Link Analysis",
        ],
        "experiments_started": False,
        "experiments_completed": False,
    }
    write_json(audit_path, audit)

    dataset_manifest_path = project_root / "02_processed_data" / "manifest.json"
    dataset_manifest = read_json(dataset_manifest_path)
    dataset_manifest["artifact"] = "IMCS21-ReMeDi-processed-dataset-v2"
    dataset_manifest["audit_sha256"] = sha256_file(audit_path)
    dataset_manifest["derived_outputs"] = output_paths
    dataset_manifest["extended_audit_summary"] = {
        "over_512_records": tokenizer_audit["totals"]["over_512_records"],
        "partial_span_alignments": tokenizer_audit["totals"][
            "partial_span_alignments"
        ],
        "missing_span_alignments": tokenizer_audit["totals"][
            "missing_span_alignments"
        ],
        "cross_split_normalized_duplicate_groups": normalized_audit[
            "cross_split_groups"
        ],
        "cross_split_near_duplicate_pairs": near_audit["cross_split_pairs"],
        "resolved_cross_split_normalized_duplicate_groups": normalized_audit[
            "resolved_cross_split_groups"
        ],
        "resolved_cross_split_near_duplicate_pairs": duplicate_audit[
            "resolved_cross_split_pairs"
        ],
        "unresolved_duplicate_review_items": duplicate_audit[
            "unresolved_duplicate_review_items"
        ],
        "imcs_linkage_dialogues": linkage_audit["dialogues"],
    }
    write_json(dataset_manifest_path, dataset_manifest)

    source_manifest_path = project_root / "00_manifest" / "SOURCE_MANIFEST.json"
    source_manifest = read_json(source_manifest_path)
    source_manifest["artifact"] = "IMCS21-ReMeDi-source-manifest-v2"
    source_manifest["provenance"] = {
        "audit_date": "2026-11-27",
        "raw_inputs_are_byte_identical": True,
        "IMCS21": {
            "local_distribution": "01_raw_inputs/IMCS21",
            "original_splits": ["train", "dev", "test"],
            "disease_metadata_fields": [
                "diagnosis",
                "self_report",
                "explicit_info",
                "report.诊断",
            ],
            "license": (
                "not stated in the local raw delivery; verify upstream terms "
                "before redistribution"
            ),
        },
        "ReMeDi": {
            "local_distribution": "01_raw_inputs/ReMeDi/ReMeDi-base.json",
            "upstream_readme": "01_raw_inputs/ReMeDi/ReMeDi-README.md",
            "citation": (
                "Yan et al., ReMeDi: Resources for Multi-domain, "
                "Multi-service, Medical Dialogues, SIGIR 2022"
            ),
            "license": "MIT (stated in ReMeDi-README.md)",
        },
        "manual_label_sidecars": {
            "local_distribution": (
                "01_raw_inputs/FROZEN_SINGLE_ANNOTATOR_LABELS"
            ),
            "label_status": "single_annotator_manually_verified_labels",
            "human_gold": False,
        },
    }
    source_manifest["derived_outputs"] = output_paths
    write_json(source_manifest_path, source_manifest)

    print(
        json.dumps(
            {
                "records": len(records),
                "spans": tokenizer_audit["totals"]["spans"],
                "over_512_records": tokenizer_audit["totals"]["over_512_records"],
                "partial_span_alignments": tokenizer_audit["totals"][
                    "partial_span_alignments"
                ],
                "missing_span_alignments": tokenizer_audit["totals"][
                    "missing_span_alignments"
                ],
                "normalized_duplicate_groups": {
                    "within_split": normalized_audit["within_split_groups"],
                    "cross_split": normalized_audit["cross_split_groups"],
                },
                "near_duplicate_pairs": {
                    "within_split": near_audit["within_split_pairs"],
                    "cross_split": near_audit["cross_split_pairs"],
                },
                "duplicate_review": {
                    "review_items": semantic_review_audit["provided_risk_items"],
                    "unresolved": duplicate_audit[
                        "unresolved_duplicate_review_items"
                    ],
                },
                "span_context_rows": tokenizer_audit["totals"][
                    "span_context_rows"
                ],
                "imcs_linkage_dialogues": linkage_audit["dialogues"],
                "derived_bio_dir": str(bio_dir),
                "context_dir": str(context_dir),
                "linkage_dir": str(linkage_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
