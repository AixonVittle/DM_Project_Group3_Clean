"""Extract label-only sidecars from the frozen single-annotator review files.

The historical JSONL files contain both raw text and annotations.  This script
keeps only the annotation fields needed to reconstruct the supervised dataset:
record identity, frozen split, text SHA-256, span boundaries, entity types, and
provenance flags.  It never writes the old preprocessed sentence text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SPLITS = ("train", "dev", "test")
ALLOWED_ENTITY_TYPES = {"AGE", "DURATION", "REL_TIME", "FAMILY", "OTHER_IPI"}
REQUIRED_FLAGS = {
    "label_status": "single_annotator_manually_verified_labels",
    "annotation_count": 1,
    "human_reviewed": True,
    "human_gold": False,
}


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of a byte sequence."""
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    """Return a stable SHA-256 digest for UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    """Hash a sidecar file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL review records and skip empty separator lines."""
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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic UTF-8 JSONL sidecars."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def extract_span(record: dict[str, Any], span: dict[str, Any], location: str) -> dict[str, Any]:
    """Validate and copy the annotation-only fields for one reviewed Span."""
    text = record.get("text")
    if not isinstance(text, str):
        raise ValueError(f"{location}: source text is not a string")

    start = span.get("start")
    end = span.get("end")
    entity_type = span.get("entity_type")
    span_text = span.get("span_text")
    label = span.get("label")

    if not isinstance(start, int) or not isinstance(end, int):
        raise ValueError(f"{location}: span offsets must be integers")
    if not 0 <= start < end <= len(text):
        raise ValueError(f"{location}: invalid span offsets {start}:{end}")
    if span_text != text[start:end]:
        raise ValueError(f"{location}: span_text does not match source offsets")
    if entity_type not in ALLOWED_ENTITY_TYPES:
        raise ValueError(f"{location}: unsupported entity_type {entity_type!r}")
    if label != "IPI":
        raise ValueError(f"{location}: expected label='IPI', found {label!r}")

    return {
        "start": start,
        "end": end,
        "span_text": span_text,
        "entity_type": entity_type,
        "label": "IPI",
    }


def main() -> None:
    """Convert frozen review JSONL files into text-hash-verified label sidecars."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing the frozen train/dev/test JSONL review files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination for label-only sidecar files.",
    )
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_ids: set[str] = set()
    source_manifest: dict[str, Any] = {}
    total_spans: Counter[str] = Counter()

    for split in SPLITS:
        source_path = source_dir / f"{split}.jsonl"
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        source_rows = read_jsonl(source_path)
        sidecar_rows: list[dict[str, Any]] = []
        split_spans: Counter[str] = Counter()

        for index, record in enumerate(source_rows, start=1):
            location = f"{source_path}:record={index}"
            record_id = record.get("id")
            if not isinstance(record_id, str) or not record_id:
                raise ValueError(f"{location}: missing id")
            if record_id in all_ids:
                raise ValueError(f"{location}: duplicate id across splits: {record_id}")
            all_ids.add(record_id)

            for key, expected in REQUIRED_FLAGS.items():
                if record.get(key) != expected:
                    raise ValueError(
                        f"{location}: {key}={record.get(key)!r}, expected {expected!r}"
                    )

            text = record.get("text")
            spans = record.get("spans")
            if not isinstance(text, str):
                raise ValueError(f"{location}: missing source text")
            if not isinstance(spans, list):
                raise ValueError(f"{location}: spans must be a list")

            extracted_spans = [
                extract_span(record, span, f"{location}:span={span_index}")
                for span_index, span in enumerate(spans, start=1)
            ]
            extracted_spans.sort(key=lambda span: (span["start"], span["end"]))
            for previous, current in zip(extracted_spans, extracted_spans[1:]):
                if current["start"] < previous["end"]:
                    raise ValueError(f"{location}: overlapping spans")

            for span in extracted_spans:
                split_spans[span["entity_type"]] += 1

            sidecar_rows.append(
                {
                    "id": record_id,
                    "dialogue_id": str(record.get("dialogue_id", "")),
                    "dataset_source": str(record.get("dataset_source", "")),
                    "frozen_split": split,
                    "text_sha256": sha256_text(text),
                    "spans": extracted_spans,
                    "label_status": REQUIRED_FLAGS["label_status"],
                    "annotation_count": 1,
                    "human_reviewed": True,
                    "human_gold": False,
                    "double_annotation_performed": False,
                    "clinician_adjudication_performed": False,
                }
            )

        sidecar_rows.sort(key=lambda row: row["id"])
        output_path = output_dir / f"{split}.jsonl"
        write_jsonl(output_path, sidecar_rows)

        total_spans.update(split_spans)
        source_manifest[split] = {
            "source_path": str(source_path),
            "source_sha256": sha256_file(source_path),
            "sidecar_path": str(output_path),
            "sidecar_sha256": sha256_file(output_path),
            "records": len(sidecar_rows),
            "records_with_spans": sum(bool(row["spans"]) for row in sidecar_rows),
            "spans": sum(len(row["spans"]) for row in sidecar_rows),
            "entity_type_counts": dict(sorted(split_spans.items())),
        }

    manifest = {
        "artifact": "frozen_single_annotator_label_sidecars",
        "label_status": REQUIRED_FLAGS["label_status"],
        "annotation_count": 1,
        "human_gold": False,
        "source_directory": str(source_dir),
        "splits": source_manifest,
        "totals": {
            "records": len(all_ids),
            "spans": sum(total_spans.values()),
            "entity_type_counts": dict(sorted(total_spans.items())),
        },
        "contract": {
            "old_preprocessed_text_copied": False,
            "old_weak_labels_used": False,
            "only_ipi_annotation_fields_retained": True,
            "span_fields_retained": ["start", "end", "span_text", "entity_type", "label"],
        },
    }
    manifest_path = output_dir / "LABEL_SIDECAR_MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
