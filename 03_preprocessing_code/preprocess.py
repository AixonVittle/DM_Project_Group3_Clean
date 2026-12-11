"""Rebuild the Chinese IMCS21 + ReMeDi IPI dataset from untouched raw files.

Design contract:
1. Raw dataset files are read-only and hash-verified.
2. Model-facing ``text`` is copied from the raw ``sentence`` field without
   character normalization.  This keeps every reviewed span offset valid.
3. Only records covered by the frozen single-annotator label sidecars are
   included.  Unreviewed records are never assigned an empty/O label.
4. ReMeDi is split by dialogue; IMCS21 uses its official split files.
5. Exact duplicated reviewed texts are resolved deterministically with
   test > dev > train priority; lower-priority copies are logged as filtered.
6. Semantic duplicate-review corrections are applied as an auditable overlay.
   The original sidecar files remain byte-identical, and the processed spans
   reflect the reviewed corrections.
7. ``O`` is never stored as a manual span label.  It is derived only as the
   complement of reviewed positive spans when character-level BIO is built.
8. A separately named ``text_clean`` field is emitted only for TF-IDF,
   clustering, and frequency analysis.  It must not be used with span offsets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


PATIENT = "\u60a3\u8005"
SPLITS = ("train", "dev", "test")
SPLIT_PRIORITY = ("test", "dev", "train")
LABEL_CORRECTION_FILENAME = "DUPLICATE_SEMANTIC_CORRECTIONS.jsonl"
REQUIRED_LABEL_FLAGS = {
    "label_status": "single_annotator_manually_verified_labels",
    "annotation_count": 1,
    "human_reviewed": True,
    "human_gold": False,
    "double_annotation_performed": False,
    "clinician_adjudication_performed": False,
}
HTML_TAG_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")
REMEDI_DEMOGRAPHIC_SUFFIX_RE = re.compile(
    r"[（(]\s*[男女]\s*[，,]\s*\d{1,3}\s*岁\s*[）)]\s*$"
)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it fully in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """Return the UTF-8 SHA-256 digest used for text-identity checks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    """Read a UTF-8 JSON file while tolerating an optional byte-order mark."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows, skipping blank lines and reporting invalid line numbers."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write deterministic UTF-8 JSONL rows with one compact object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def has_cjk(text: str) -> bool:
    """Return whether text contains at least one basic CJK character."""
    return any(
        "\u3400" <= char <= "\u4dbf" or "\u4e00" <= char <= "\u9fff"
        for char in text
    )


def hash_split(identifier: str, dev_ratio: float, test_ratio: float) -> str:
    """Assign a dialogue to train/dev/test deterministically from its hash."""
    digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
    fraction = int(digest[:8], 16) / 0xFFFFFFFF
    if fraction < test_ratio:
        return "test"
    if fraction < test_ratio + dev_ratio:
        return "dev"
    return "train"


def clean_for_analysis(text: str) -> str:
    """Create a non-offset-preserving text view for statistical baselines."""

    cleaned = unicodedata.normalize("NFKC", html.unescape(text))
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = URL_RE.sub(" <URL> ", cleaned)
    cleaned = EMAIL_RE.sub(" <EMAIL> ", cleaned)

    output: list[str] = []
    for char in cleaned:
        category = unicodedata.category(char)
        if category.startswith("C") or category in {"So", "Sk", "Cs"}:
            if char.isspace():
                output.append(" ")
            continue
        output.append(char)

    cleaned = WHITESPACE_RE.sub(" ", "".join(output)).strip()
    return cleaned


def add_filtered(
    filtered: list[dict[str, Any]],
    record: dict[str, Any],
    reason: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Append a compact, auditable reason for excluding one candidate record."""
    entry = {
        "id": record.get("id"),
        "dialogue_id": record.get("dialogue_id"),
        "dataset_source": record.get("dataset_source"),
        "split": record.get("split"),
        "reason": reason,
        "text_length": len(record.get("text", "")),
    }
    if details:
        entry.update(details)
    filtered.append(entry)


def basic_filter(
    record: dict[str, Any],
    *,
    min_chars: int,
    max_chars: int,
    filtered: list[dict[str, Any]],
) -> bool:
    """Apply length and CJK checks without modifying the original sentence."""
    text = record["text"]
    if not text or len(text) < min_chars:
        add_filtered(filtered, record, "empty_or_too_short")
        return False
    if len(text) > max_chars:
        add_filtered(filtered, record, "too_long")
        return False
    if not has_cjk(text):
        add_filtered(filtered, record, "no_cjk")
        return False
    return True


def iter_imcs_candidates(
    project_root: Path,
    *,
    min_chars: int,
    max_chars: int,
    filtered: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract patient turns from IMCS21 while preserving official splits."""
    candidates: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}

    for split in SPLITS:
        relative_path = Path("01_raw_inputs") / "IMCS21" / "dataset" / f"{split}.json"
        path = project_root / relative_path
        data = read_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a dialogue-keyed JSON object")

        dialogue_count = len(data)
        turn_count = 0
        patient_turn_count = 0
        kept_before_label_join = 0

        for dialogue_id, dialogue in data.items():
            if not isinstance(dialogue, dict):
                raise ValueError(f"{path}: dialogue {dialogue_id!r} is not an object")
            turns = dialogue.get("dialogue")
            if not isinstance(turns, list):
                raise ValueError(f"{path}: dialogue {dialogue_id!r} has no dialogue list")

            for turn in turns:
                turn_count += 1
                if str(turn.get("speaker", "")) != PATIENT:
                    continue
                patient_turn_count += 1
                text = turn.get("sentence")
                if not isinstance(text, str):
                    raise ValueError(
                        f"{path}: dialogue={dialogue_id} sentence_id={turn.get('sentence_id')} "
                        "has a non-string sentence"
                    )
                record = {
                    "id": f"{dialogue_id}:{turn.get('sentence_id', '')}",
                    "dialogue_id": str(dialogue_id),
                    "dataset_source": "IMCS21",
                    "speaker": PATIENT,
                    "split": split,
                    "original_split": split,
                    "split_method": "official_source_split",
                    "text": text,
                    "source_file": relative_path.as_posix(),
                }
                if basic_filter(
                    record,
                    min_chars=min_chars,
                    max_chars=max_chars,
                    filtered=filtered,
                ):
                    candidates.append(record)
                    kept_before_label_join += 1

        stats[split] = {
            "dialogues": dialogue_count,
            "turns": turn_count,
            "patient_turns": patient_turn_count,
            "candidates_after_basic_filter": kept_before_label_join,
        }

    return candidates, stats


def iter_remedi_candidates(
    project_root: Path,
    *,
    min_chars: int,
    max_chars: int,
    dev_ratio: float,
    test_ratio: float,
    filtered: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract patient turns from ReMeDi and split complete dialogues by hash."""
    relative_path = Path("01_raw_inputs") / "ReMeDi" / "ReMeDi-base.json"
    path = project_root / relative_path
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list")

    candidates: list[dict[str, Any]] = []
    turn_count = 0
    patient_turn_count = 0
    split_counts: Counter[str] = Counter()

    for dialogue in data:
        if not isinstance(dialogue, dict):
            raise ValueError(f"{path}: expected dialogue objects")
        raw_dialogue_id = str(dialogue.get("dialogue", ""))
        dialogue_id = f"remedi:{raw_dialogue_id}"
        split = hash_split(dialogue_id, dev_ratio=dev_ratio, test_ratio=test_ratio)
        turns = dialogue.get("information")
        if not isinstance(turns, list):
            raise ValueError(f"{path}: dialogue {raw_dialogue_id!r} has no information list")

        for turn in turns:
            turn_count += 1
            if str(turn.get("role", "")) != "patient":
                continue
            patient_turn_count += 1
            text = turn.get("sentence")
            if not isinstance(text, str):
                raise ValueError(
                    f"{path}: dialogue={raw_dialogue_id} turn={turn.get('turn')} "
                    "has a non-string sentence"
                )
            record = {
                "id": f"{dialogue_id}:{turn.get('turn', '')}",
                "dialogue_id": dialogue_id,
                "dataset_source": "ReMeDi",
                "speaker": "patient",
                "split": split,
                "original_split": None,
                "split_method": "dialogue_sha256_15_15",
                "text": text,
                "source_file": relative_path.as_posix(),
            }
            if basic_filter(
                record,
                min_chars=min_chars,
                max_chars=max_chars,
                filtered=filtered,
            ):
                candidates.append(record)
                split_counts[split] += 1

    stats = {
        "dialogues": len(data),
        "turns": turn_count,
        "patient_turns": patient_turn_count,
        "candidates_after_basic_filter": sum(split_counts.values()),
        "candidate_split_counts": dict(sorted(split_counts.items())),
    }
    return candidates, stats


def load_label_sidecars(
    project_root: Path,
    allowed_entity_types: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load frozen label-only sidecars and validate provenance and label flags."""
    label_dir = (
        project_root / "01_raw_inputs" / "FROZEN_SINGLE_ANNOTATOR_LABELS"
    )
    by_id: dict[str, dict[str, Any]] = {}
    manifest: dict[str, Any] = {}
    all_spans: Counter[str] = Counter()

    for split in SPLITS:
        path = label_dir / f"{split}.jsonl"
        rows = read_jsonl(path)
        split_spans: Counter[str] = Counter()
        for row in rows:
            record_id = row.get("id")
            if not isinstance(record_id, str) or not record_id:
                raise ValueError(f"{path}: missing id")
            if record_id in by_id:
                raise ValueError(f"{path}: duplicate label id {record_id}")
            if row.get("frozen_split") != split:
                raise ValueError(f"{path}: split mismatch for {record_id}")
            for key, expected in REQUIRED_LABEL_FLAGS.items():
                if row.get(key) != expected:
                    raise ValueError(
                        f"{path}: {record_id} has {key}={row.get(key)!r}; "
                        f"expected {expected!r}"
                    )

            spans = row.get("spans")
            if not isinstance(spans, list):
                raise ValueError(f"{path}: {record_id} spans must be a list")
            normalized: list[dict[str, Any]] = []
            for span in spans:
                entity_type = span.get("entity_type")
                if entity_type not in allowed_entity_types:
                    raise ValueError(
                        f"{path}: {record_id} has unsupported entity_type {entity_type!r}"
                    )
                if span.get("label") != "IPI":
                    raise ValueError(f"{path}: {record_id} has non-IPI label")
                normalized.append(
                    {
                        "start": span["start"],
                        "end": span["end"],
                        "span_text": span["span_text"],
                        "label": "IPI",
                        "entity_type": entity_type,
                    }
                )
                split_spans[entity_type] += 1
            normalized.sort(key=lambda span: (span["start"], span["end"]))
            enriched = dict(row)
            enriched["spans"] = normalized
            by_id[record_id] = enriched

        all_spans.update(split_spans)
        manifest[split] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "records": len(rows),
            "records_with_spans": sum(bool(row.get("spans")) for row in rows),
            "spans": sum(len(row.get("spans", [])) for row in rows),
            "entity_type_counts": dict(sorted(split_spans.items())),
        }

    manifest["totals"] = {
        "records": len(by_id),
        "spans": sum(all_spans.values()),
        "entity_type_counts": dict(sorted(all_spans.items())),
    }
    return by_id, manifest


def normalize_reviewed_spans(
    record_id: str,
    spans: list[dict[str, Any]],
    allowed_entity_types: set[str],
) -> list[dict[str, Any]]:
    """Validate and normalize a reviewed span list without inventing labels."""

    if not isinstance(spans, list):
        raise ValueError(f"{record_id}: replacement_spans must be a list")
    normalized: list[dict[str, Any]] = []
    for span in spans:
        entity_type = span.get("entity_type")
        if entity_type not in allowed_entity_types:
            raise ValueError(
                f"{record_id}: unsupported correction entity_type {entity_type!r}"
            )
        if span.get("label") != "IPI":
            raise ValueError(f"{record_id}: correction span label must be IPI")
        normalized.append(
            {
                "start": span["start"],
                "end": span["end"],
                "span_text": span["span_text"],
                "label": "IPI",
                "entity_type": entity_type,
            }
        )
    normalized.sort(key=lambda span: (span["start"], span["end"]))
    return normalized


def apply_label_corrections(
    labels_by_id: dict[str, dict[str, Any]],
    project_root: Path,
    allowed_entity_types: set[str],
) -> dict[str, Any]:
    """Apply the reviewed duplicate-conflict adjudication as an overlay.

    A KEEP adjudication is retained in the audit but does not change a sidecar.
    A REPLACE_SPANS adjudication must have the exact reviewed text hash and is
    validated against the raw sentence by the normal join stage.
    """

    path = (
        project_root
        / "01_raw_inputs"
        / "FROZEN_SINGLE_ANNOTATOR_LABELS"
        / LABEL_CORRECTION_FILENAME
    )
    if not path.exists():
        return {
            "path": str(path.relative_to(project_root)),
            "sha256": None,
            "rows": 0,
            "keep": 0,
            "replace_spans": 0,
            "corrected_record_ids": [],
            "status": "NO_OVERLAY_FILE",
        }

    rows = read_jsonl(path)
    keep = 0
    replaced = 0
    corrected_ids: list[str] = []
    seen_ids: set[str] = set()
    for line_number, row in enumerate(rows, start=1):
        record_id = row.get("id")
        if not isinstance(record_id, str) or not record_id:
            raise ValueError(f"{path}:{line_number}: missing correction id")
        if record_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate correction id {record_id}")
        seen_ids.add(record_id)
        label_row = labels_by_id.get(record_id)
        if label_row is None:
            raise ValueError(f"{path}:{line_number}: unknown correction id {record_id}")
        frozen_split = row.get("frozen_split")
        if frozen_split != label_row["frozen_split"]:
            raise ValueError(
                f"{path}:{line_number}: split mismatch for {record_id}"
            )
        expected_hash = row.get("text_sha256")
        if expected_hash != label_row["text_sha256"]:
            raise ValueError(
                f"{path}:{line_number}: text hash mismatch for {record_id}"
            )

        decision = row.get("decision")
        if decision == "KEEP":
            keep += 1
            label_row["semantic_review_decision"] = "KEEP"
            label_row["semantic_review_reason"] = row.get("reason")
            continue
        if decision != "REPLACE_SPANS":
            raise ValueError(
                f"{path}:{line_number}: unsupported decision {decision!r}"
            )
        replacement = normalize_reviewed_spans(
            record_id,
            row.get("replacement_spans"),
            allowed_entity_types,
        )
        label_row["spans"] = replacement
        label_row["semantic_review_decision"] = "REPLACE_SPANS"
        label_row["semantic_review_reason"] = row.get("reason")
        label_row["semantic_review_correction_line"] = line_number
        replaced += 1
        corrected_ids.append(record_id)

    return {
        "path": str(path.relative_to(project_root)),
        "sha256": sha256_file(path),
        "rows": len(rows),
        "keep": keep,
        "replace_spans": replaced,
        "corrected_record_ids": sorted(corrected_ids),
        "status": "APPLIED",
    }


def join_and_validate_labels(
    candidates: list[dict[str, Any]],
    labels_by_id: dict[str, dict[str, Any]],
    *,
    allowed_entity_types: set[str],
    filtered: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Join reviewed labels to untouched raw text and validate every offset."""
    by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    candidate_ids = {record["id"] for record in candidates}
    missing_from_raw = sorted(set(labels_by_id) - candidate_ids)
    if missing_from_raw:
        examples = missing_from_raw[:20]
        raise ValueError(
            f"{len(missing_from_raw)} reviewed ids are absent from raw/basic-filtered "
            f"candidates; examples={examples}"
        )

    used_label_ids: set[str] = set()
    for record in candidates:
        label_row = labels_by_id.get(record["id"])
        if label_row is None:
            add_filtered(
                filtered,
                record,
                "unreviewed_no_single_annotator_label",
            )
            continue
        used_label_ids.add(record["id"])

        if record["split"] != label_row["frozen_split"]:
            raise ValueError(
                f"{record['id']}: regenerated split {record['split']} does not match "
                f"frozen split {label_row['frozen_split']}"
            )
        if record["dataset_source"] != label_row["dataset_source"]:
            raise ValueError(f"{record['id']}: dataset_source mismatch")
        if record["dialogue_id"] != label_row["dialogue_id"]:
            raise ValueError(f"{record['id']}: dialogue_id mismatch")
        if sha256_text(record["text"]) != label_row["text_sha256"]:
            raise ValueError(f"{record['id']}: raw text differs from reviewed text hash")

        spans = label_row["spans"]
        previous_end = -1
        for span in spans:
            start = span["start"]
            end = span["end"]
            if not isinstance(start, int) or not isinstance(end, int):
                raise ValueError(f"{record['id']}: non-integer span offset")
            if not 0 <= start < end <= len(record["text"]):
                raise ValueError(f"{record['id']}: invalid span {start}:{end}")
            if span["span_text"] != record["text"][start:end]:
                raise ValueError(f"{record['id']}: span text/offset mismatch")
            if span["entity_type"] not in allowed_entity_types:
                raise ValueError(f"{record['id']}: illegal entity type")
            if start < previous_end:
                raise ValueError(f"{record['id']}: spans overlap")
            previous_end = end

        by_split[record["split"]].append(
            {
                "id": record["id"],
                "dialogue_id": record["dialogue_id"],
                "split": record["split"],
                "final_split": record["split"],
                "original_split": record["original_split"],
                "split_method": record["split_method"],
                "dataset_source": record["dataset_source"],
                "source_file": record["source_file"],
                "speaker": record["speaker"],
                "text": record["text"],
                "text_sha256": sha256_text(record["text"]),
                "spans": spans,
                **REQUIRED_LABEL_FLAGS,
                "training_ready": True,
                "raw_text_preserved": True,
                "text_cleaning_applied_to_model_text": False,
                "is_remedi_demographic_suffix": (
                    record["dataset_source"] == "ReMeDi"
                    and REMEDI_DEMOGRAPHIC_SUFFIX_RE.search(record["text"]) is not None
                ),
            }
        )

    unused_labels = sorted(set(labels_by_id) - used_label_ids)
    if unused_labels:
        raise ValueError(f"reviewed labels not joined: {unused_labels[:20]}")
    return by_split


def deduplicate_reviewed(
    by_split: dict[str, list[dict[str, Any]]],
    *,
    filtered: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Remove exact duplicate texts using the documented test/dev/train priority."""
    seen: dict[str, dict[str, Any]] = {}
    output: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    for split in SPLIT_PRIORITY:
        for record in sorted(by_split[split], key=lambda row: row["id"]):
            duplicate = seen.get(record["text"])
            if duplicate is not None:
                add_filtered(
                    filtered,
                    record,
                    "exact_duplicate_lower_split_priority",
                    {
                        "duplicate_kept_id": duplicate["id"],
                        "duplicate_kept_split": duplicate["split"],
                    },
                )
                continue
            seen[record["text"]] = record
            output[split].append(record)
    return output


def summarize_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute record, Span, source, dialogue, and text-length summary statistics."""
    lengths = sorted(len(record["text"]) for record in records)
    span_types: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for record in records:
        source_counts[record["dataset_source"]] += 1
        for span in record["spans"]:
            span_types[span["entity_type"]] += 1

    def percentile(fraction: float) -> int:
        if not lengths:
            return 0
        index = min(len(lengths) - 1, round((len(lengths) - 1) * fraction))
        return lengths[index]

    return {
        "records": len(records),
        "records_with_spans": sum(bool(record["spans"]) for record in records),
        "records_without_spans": sum(not record["spans"] for record in records),
        "spans": sum(len(record["spans"]) for record in records),
        "span_type_counts": dict(sorted(span_types.items())),
        "source_record_counts": dict(sorted(source_counts.items())),
        "dialogue_count": len({record["dialogue_id"] for record in records}),
        "text_length": {
            "min": lengths[0] if lengths else 0,
            "p50": percentile(0.50),
            "p90": percentile(0.90),
            "p99": percentile(0.99),
            "max": lengths[-1] if lengths else 0,
        },
    }


def write_label_distribution(
    path: Path,
    split_stats: dict[str, dict[str, Any]],
) -> None:
    """Write the per-split label distribution table used by the audit report."""
    labels = ("AGE", "DURATION", "REL_TIME", "FAMILY", "OTHER_IPI")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", *labels, "total_spans", "records"])
        for split in SPLITS:
            counts = split_stats[split]["span_type_counts"]
            writer.writerow(
                [
                    split,
                    *(counts.get(label, 0) for label in labels),
                    split_stats[split]["spans"],
                    split_stats[split]["records"],
                ]
            )


def overlap_report(
    by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Measure ID, exact-text, and dialogue overlap across split pairs."""
    ids = {
        split: {record["id"] for record in records}
        for split, records in by_split.items()
    }
    texts = {
        split: {record["text"] for record in records}
        for split, records in by_split.items()
    }
    dialogues = {
        split: {record["dialogue_id"] for record in records}
        for split, records in by_split.items()
    }
    pairs = (("train", "dev"), ("train", "test"), ("dev", "test"))
    return {
        f"{left}_{right}": {
            "id_overlap": len(ids[left] & ids[right]),
            "text_overlap": len(texts[left] & texts[right]),
            "dialogue_overlap": len(dialogues[left] & dialogues[right]),
        }
        for left, right in pairs
    }


def main() -> None:
    """Run raw-hash validation, extraction, label joining, splitting, and audit output."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    config = read_json(project_root / "03_preprocessing_code" / "config.json")

    raw_hashes: dict[str, Any] = {}
    for relative_path, expected_hash in config["expected_raw_sha256"].items():
        path = project_root / relative_path
        actual_hash = sha256_file(path)
        raw_hashes[relative_path] = {
            "path": str(path),
            "expected_sha256": expected_hash,
            "actual_sha256": actual_hash,
            "matches": actual_hash == expected_hash,
            "bytes": path.stat().st_size,
        }
    invalid_raw = [
        path for path, details in raw_hashes.items() if not details["matches"]
    ]
    if invalid_raw:
        raise ValueError(f"raw file hash mismatch: {invalid_raw}")

    filtered_records: list[dict[str, Any]] = []
    imcs_candidates, imcs_stats = iter_imcs_candidates(
        project_root,
        min_chars=config["min_chars"],
        max_chars=config["max_chars"],
        filtered=filtered_records,
    )
    remedi_candidates, remedi_stats = iter_remedi_candidates(
        project_root,
        min_chars=config["min_chars"],
        max_chars=config["max_chars"],
        dev_ratio=config["remedi_dev_ratio"],
        test_ratio=config["remedi_test_ratio"],
        filtered=filtered_records,
    )

    labels_by_id, label_stats = load_label_sidecars(
        project_root,
        set(config["allowed_entity_types"]),
    )
    correction_stats = apply_label_corrections(
        labels_by_id,
        project_root,
        set(config["allowed_entity_types"]),
    )
    label_stats["semantic_corrections"] = correction_stats
    by_split = join_and_validate_labels(
        [*imcs_candidates, *remedi_candidates],
        labels_by_id,
        allowed_entity_types=set(config["allowed_entity_types"]),
        filtered=filtered_records,
    )
    by_split = deduplicate_reviewed(by_split, filtered=filtered_records)

    output_dir = project_root / "02_processed_data"
    output_hashes: dict[str, Any] = {}
    for split in SPLITS:
        output_path = output_dir / f"{split}.jsonl"
        write_jsonl(output_path, by_split[split])
        output_hashes[split] = {
            "path": str(output_path),
            "sha256": sha256_file(output_path),
            "bytes": output_path.stat().st_size,
        }

    analysis_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        analysis_rows[split] = []
        for record in by_split[split]:
            cleaned = clean_for_analysis(record["text"])
            analysis_rows[split].append(
                {
                    "id": record["id"],
                    "split": split,
                    "dataset_source": record["dataset_source"],
                    "text_clean": cleaned,
                    "text_clean_sha256": sha256_text(cleaned),
                    "offset_compatible_with_spans": False,
                }
            )
        write_jsonl(
            output_dir / "analysis_text" / f"{split}_text_clean.jsonl",
            analysis_rows[split],
        )

    filtered_path = project_root / "04_audit_reports" / "FILTERED_RECORDS.jsonl"
    write_jsonl(filtered_path, sorted(filtered_records, key=lambda row: str(row["id"])))

    split_stats = {
        split: summarize_split(by_split[split])
        for split in SPLITS
    }
    filter_counts = Counter(record["reason"] for record in filtered_records)
    filter_counts_by_source: dict[str, Counter[str]] = {}
    for record in filtered_records:
        source = str(record["dataset_source"])
        filter_counts_by_source.setdefault(source, Counter())[record["reason"]] += 1
    duplicate_drops = [
        record
        for record in filtered_records
        if record["reason"] == "exact_duplicate_lower_split_priority"
    ]
    remedi_demographic_counts = {
        split: sum(
            record["is_remedi_demographic_suffix"]
            for record in by_split[split]
        )
        for split in SPLITS
    }

    overlaps = overlap_report(by_split)
    all_summary = summarize_split([record for split in SPLITS for record in by_split[split]])

    audit = {
        "artifact": "IMCS21-ReMeDi-preprocessing-audit",
        "project_root": str(project_root),
        "raw_inputs": {
            "files": raw_hashes,
            "all_expected_hashes_match": True,
        },
        "raw_scan": {
            "IMCS21": imcs_stats,
            "ReMeDi": remedi_stats,
        },
        "labels": label_stats,
        "filters": {
            "rules": {
                "min_chars": config["min_chars"],
                "max_chars": config["max_chars"],
                "must_contain_cjk": True,
                "model_text_stripping": False,
                "model_text_normalization": False,
                "unreviewed_records_receive_O_label": False,
                "manual_spans_receive_O_label": False,
                "O_label_source": (
                    "derived BIO complement of reviewed positive spans only"
                ),
            },
            "counts_by_reason": dict(sorted(filter_counts.items())),
            "counts_by_source_and_reason": {
                source: dict(sorted(counts.items()))
                for source, counts in sorted(filter_counts_by_source.items())
            },
            "filtered_records_path": str(filtered_path),
            "filtered_records_sha256": sha256_file(filtered_path),
        },
        "splits": split_stats,
        "totals": all_summary,
        "deduplication": {
            "exact_duplicate_texts_removed": len(duplicate_drops),
            "priority": "test > dev > train",
            "behavior": (
                "keep the first occurrence under the priority order and log "
                "all lower-priority exact duplicates"
            ),
            "removed_records_path": str(filtered_path),
            "normalized_and_near_duplicate_policy": (
                "retain records; assign stable duplicate groups and evaluate "
                "with group-aware/duplicate-robust reporting"
            ),
        },
        "derived_metadata": {
            "remedi_demographic_suffix_records": remedi_demographic_counts,
            "remedi_demographic_suffix_definition": (
                "ReMeDi sentence ends with a parenthesized source artifact "
                "such as (男,49岁); this flag is metadata only and does not "
                "alter the raw text or IPI labels"
            ),
        },
        "overlap": overlaps,
        "audit": {
            "raw_files_byte_identical_to_verified_inputs": True,
            "all_reviewed_ids_joined_once": True,
            "all_model_texts_copied_from_raw_sentences": True,
            "all_span_offsets_valid": True,
            "all_span_texts_match": True,
            "all_entity_types_allowed": True,
            "manual_spans_contain_no_O_label": True,
            "O_labels_are_derived_only": True,
            "semantic_duplicate_review_overlay_applied": (
                correction_stats["status"] == "APPLIED"
            ),
            "all_label_status_single_annotator": True,
            "all_records_training_ready": True,
            "id_overlap_free": all(
                details["id_overlap"] == 0 for details in overlaps.values()
            ),
            "text_overlap_free": all(
                details["text_overlap"] == 0 for details in overlaps.values()
            ),
            "dialogue_overlap_free": all(
                details["dialogue_overlap"] == 0 for details in overlaps.values()
            ),
            "original_split_preserved": True,
            "split_method_recorded": True,
            "analysis_text_is_not_offset_compatible": True,
        },
        "outputs": output_hashes,
        "label_status": REQUIRED_LABEL_FLAGS["label_status"],
        "human_gold": False,
        "double_annotation_performed": False,
        "clinician_adjudication_performed": False,
    }
    if not all(
        [
            audit["audit"]["id_overlap_free"],
            audit["audit"]["text_overlap_free"],
            audit["audit"]["dialogue_overlap_free"],
        ]
    ):
        raise ValueError("split overlap detected")

    audit_path = project_root / "04_audit_reports" / "PREPROCESSING_AUDIT.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_label_distribution(
        project_root / "04_audit_reports" / "LABEL_DISTRIBUTION.csv",
        split_stats,
    )

    source_manifest = {
        "artifact": "IMCS21-ReMeDi-source-manifest",
        "composition": {
            "datasets": ["IMCS21", "ReMeDi"],
            "IMCS21_split": "official train.json/dev.json/test.json",
            "IMCS21_record_unit": "patient sentence/turn",
            "IMCS21_id": "dialogue_id:sentence_id",
            "ReMeDi_split": "dialogue-level SHA-256; test<0.15, dev<0.30, otherwise train",
            "ReMeDi_record_unit": "patient turn",
            "ReMeDi_id": "remedi:dialogue_id:turn_id",
            "exact_text_duplicate_policy": "test > dev > train",
            "split_schema": {
                "final_split": "authoritative split used by all experiments",
                "split": "backward-compatible alias of final_split",
                "original_split": (
                    "IMCS21 official split; null for ReMeDi because no official "
                    "split is supplied"
                ),
                "split_method": (
                    "official_source_split for IMCS21; "
                    "dialogue_sha256_15_15 for ReMeDi"
                ),
            },
            "exact_text_duplicate_behavior": (
                "keep test over dev over train and log lower-priority copies "
                "in FILTERED_RECORDS.jsonl"
            ),
            "semantic_duplicate_review_overlay": (
                "01_raw_inputs/FROZEN_SINGLE_ANNOTATOR_LABELS/"
                "DUPLICATE_SEMANTIC_CORRECTIONS.jsonl"
            ),
            "normalized_and_near_duplicate_behavior": (
                "do not delete automatically; retain stable groups for "
                "duplicate-robust evaluation"
            ),
        },
        "raw_files": raw_hashes,
        "label_sidecars": label_stats,
        "model_facing_text_contract": {
            "field": "text",
            "source": "raw sentence field",
            "strip": False,
            "normalize": False,
            "span_offsets_compatible": True,
        },
        "analysis_text_contract": {
            "field": "text_clean",
            "source": "derived from text",
            "span_offsets_compatible": False,
            "intended_use": ["TF-IDF", "clustering", "token/frequency analysis"],
        },
    }
    (project_root / "00_manifest" / "SOURCE_MANIFEST.json").write_text(
        json.dumps(source_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    dataset_manifest = {
        "artifact": "IMCS21-ReMeDi-processed-dataset-v2",
        "project_name": config["project_name"],
        "language": "zh",
        "allowed_entity_types": config["allowed_entity_types"],
        "label_status": REQUIRED_LABEL_FLAGS["label_status"],
        "human_gold": False,
        "annotation_count": 1,
        "double_annotation_performed": False,
        "clinician_adjudication_performed": False,
        "filters": audit["filters"]["rules"],
        "split_schema": source_manifest["composition"]["split_schema"],
        "deduplication": audit["deduplication"],
        "semantic_label_corrections": correction_stats,
        "splits": split_stats,
        "totals": all_summary,
        "overlap": overlaps,
        "audit_path": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "outputs": output_hashes,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(dataset_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# IMCS21 + ReMeDi 数据预处理报告",
        "",
        "## 1. 数据来源与原样性",
        "",
        "原始 IMCS21 和 ReMeDi 文件已按字节原样复制，并在预处理前进行 SHA-256 校验。"
        "监督训练文本直接使用原始 `sentence` 字段，不执行 strip、字符归一化或标点重写，"
        "因此所有单人复核 span 的 offset 仍与原文一致。",
        "",
        "## 2. 两个数据集如何拼接",
        "",
        "```text",
        "IMCS21 官方 train/dev/test.json",
        "  -> 仅保留 speaker == 患者",
        "  -> id = dialogue_id:sentence_id",
        "  -> 继承官方 split",
        "",
        "ReMeDi-base.json",
        "  -> 仅保留 role == patient",
        "  -> id = remedi:dialogue_id:turn_id",
        "  -> 以 dialogue_id 的 SHA-256 做对话级切分",
        "",
        "两边合并",
        "  -> 基础过滤",
        "  -> 仅保留有单人复核标签的记录",
        "  -> 应用重复冲突语义复核 overlay",
        "  -> 精确重复检查",
        "  -> 输出 train/dev/test",
        "```",
        "",
        "## 3. 标签口径",
        "",
        "```text",
        "label_status = single_annotator_manually_verified_labels",
        "annotation_count = 1",
        "human_reviewed = true",
        "human_gold = false",
        "```",
        "",
        "本轮只继承已有的单人审核 IPI span 标签。旧弱标签、旧规则自动标签和未复核记录的"
        "假定 O 标签均未进入新数据集。人工 sidecar 中不存储 O；字符级 O 只由 BIO "
        "派生器根据“未被任何已复核正 span 覆盖”自动生成。O 是训练目标的一部分，"
        "不能从训练集删除，否则模型无法学习负样本。",
        "",
        "重复冲突复核修正通过独立 overlay 应用，原始 sidecar 文件保持字节不变：",
        "",
        "```text",
        f"corrections rows: {correction_stats['rows']}",
        f"KEEP: {correction_stats['keep']}",
        f"REPLACE_SPANS: {correction_stats['replace_spans']}",
        "```",
        "",
        "统计口径必须分开：",
        "",
        "```text",
        f"frozen sidecar spans = {label_stats['totals']['spans']}",
        f"semantic-review overlay delta = {all_summary['spans'] - label_stats['totals']['spans']:+d} spans",
        f"processed reviewed spans = {all_summary['spans']}",
        "```",
        "",
        "`frozen sidecar spans` 是原始冻结标签文件的统计；`processed reviewed spans` "
        "是应用语义复核 overlay 后进入正式数据的统计。两者不能混写。",
        "",
        "重复语义复核账本完成后，独立派生审计必须确认 `review_required = true` "
        "为零、账本覆盖当前全部 `semantic_review_required = true` 项，并且 "
        "`unresolved_duplicate_review_items = 0`。当前 55 条历史复核均已关闭；"
        "其中 6 条因后续标签修订不再触发当前语义复核，但仍保留在不可变账本中。",
        "",
        "## 4. 数据规模",
        "",
        "| Split | Records | Positive | Spans | IMCS21 | ReMeDi |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        stats = split_stats[split]
        report_lines.append(
            f"| {split} | {stats['records']} | {stats['records_with_spans']} | "
            f"{stats['spans']} | {stats['source_record_counts'].get('IMCS21', 0)} | "
            f"{stats['source_record_counts'].get('ReMeDi', 0)} |"
        )
    report_lines.extend(
        [
            "",
            "## 5. 标签分布",
            "",
            "| Split | AGE | DURATION | REL_TIME | FAMILY | OTHER_IPI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for split in SPLITS:
        counts = split_stats[split]["span_type_counts"]
        report_lines.append(
            f"| {split} | {counts.get('AGE', 0)} | {counts.get('DURATION', 0)} | "
            f"{counts.get('REL_TIME', 0)} | {counts.get('FAMILY', 0)} | "
            f"{counts.get('OTHER_IPI', 0)} |"
        )
    report_lines.extend(
        [
            "",
            "## 6. 关键审计结果",
            "",
            "```text",
            f"raw hash verified: {audit['raw_inputs']['all_expected_hashes_match']}",
            f"all reviewed ids joined exactly once: {audit['audit']['all_reviewed_ids_joined_once']}",
            f"all span offsets valid: {audit['audit']['all_span_offsets_valid']}",
            f"all span texts match offsets: {audit['audit']['all_span_texts_match']}",
            f"id overlap free: {audit['audit']['id_overlap_free']}",
            f"text overlap free: {audit['audit']['text_overlap_free']}",
            f"dialogue overlap free: {audit['audit']['dialogue_overlap_free']}",
            f"manual spans contain O: {not audit['audit']['manual_spans_contain_no_O_label']}",
            f"O labels derived only: {audit['audit']['O_labels_are_derived_only']}",
            "unreviewed records assigned O: False",
            "```",
            "",
            "## 7. BIO 与 token loss 边界",
            "",
            "人工 sidecar 只保存正向 IPI span，不手动保存 `O`。派生字符级 BIO 时，"
            "先把已复核句子的所有字符初始化为 `O`，再用人工 span 覆盖为 "
            "`B-<TYPE>` / `I-<TYPE>`；`spans = []` 只在整句已复核时表示无 IPI。"
            "最终训练目标必须保留 `O`，否则模型无法学习负样本。未复核记录被排除，"
            "不会被自动补成 `O`。",
            "",
            "WordPiece 视图中，`[CLS]`、`[SEP]` 和跨越人工 span 边界的 token 使用 "
            "`bio_label_id = -100` 且 `token_loss_mask = 0`。可读 `bio_labels` "
            "可以保留诊断信息，但不能把被忽略 token 当作实际 loss 目标。",
            "",
            "## 8. 清洗字段的边界",
            "",
            "`text` 是模型训练字段，保留原始字符，可用于 span offset。"
            "`02_processed_data/analysis_text/*_text_clean.jsonl` 中的 `text_clean` "
            "仅用于 TF-IDF、聚类和词频分析，不能与 span offset 混用。",
            "",
            "## 9. 产物",
            "",
            "- `01_raw_inputs/`：原样原始数据与冻结单人标签 sidecar",
            "- `02_processed_data/train.jsonl`、`dev.jsonl`、`test.jsonl`：监督数据",
            "- `02_processed_data/analysis_text/`：非 offset 兼容的分析文本",
            "- `05_experiments/derived_bio/`：自动补齐 `O` 的字符级与 WordPiece BIO",
            "- `04_audit_reports/PREPROCESSING_AUDIT.json`：完整审计",
            "- `04_audit_reports/DUPLICATE_AUDIT.json`：重复复核关闭状态",
            "- `04_audit_reports/FILTERED_RECORDS.jsonl`：过滤原因明细",
            "- `04_audit_reports/LABEL_DISTRIBUTION.csv`：标签分布",
            "",
        ]
    )
    (project_root / "04_audit_reports" / "PREPROCESSING_REPORT_CN.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "records": all_summary["records"],
                "spans": all_summary["spans"],
                "splits": split_stats,
                "audit": audit["audit"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
