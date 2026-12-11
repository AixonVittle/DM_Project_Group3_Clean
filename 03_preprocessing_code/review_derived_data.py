"""Validate derived artifacts and write a machine-readable review report.

This script is read-only with respect to the source sentences and labels.  It
checks the reconstructed dataset, derived BIO/context/linkage artifacts, and
the documentation contract before any course experiment is started.
"""

from __future__ import annotations

import json
import hashlib
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SPLITS = ("train", "dev", "test")
ALLOWED_BIO = {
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
}
REQUIRED_MODEL_FIELDS = {
    "id",
    "dialogue_id",
    "dataset_source",
    "final_split",
    "original_split",
    "split_method",
    "text",
    "text_sha256",
    "spans",
    "label_status",
    "human_gold",
}
FORBIDDEN_MODEL_FIELDS = {
    "diagnosis",
    "report_diagnoses",
    "self_report",
    "explicit_info",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def status(condition: bool, *, warn: bool = False) -> str:
    if condition:
        return "PASS"
    return "WARN" if warn else "FAIL"


def main() -> None:
    """Validate downloaded and derived artifacts without modifying raw labels.

    The review checks record counts, split aliases, forbidden diagnosis fields,
    character BIO, tokenizer alignment, duplicate policy, and context/linkage
    contracts before any experiment is allowed to start.
    """

    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "02_processed_data"
    report_dir = project_root / "04_audit_reports"
    bio_dir = project_root / "05_experiments" / "derived_bio"
    context_dir = project_root / "05_experiments" / "derived_context"
    linkage_dir = project_root / "05_experiments" / "derived_linkage"

    processed = {
        split: read_jsonl(processed_dir / f"{split}.jsonl")
        for split in SPLITS
    }
    char_bio = {
        split: read_jsonl(bio_dir / f"{split}_char_bio.jsonl")
        for split in SPLITS
    }
    bert_bio = {
        split: read_jsonl(bio_dir / f"{split}_bert_bio.jsonl")
        for split in SPLITS
    }
    span_context = {
        split: read_jsonl(context_dir / f"{split}_span_context.jsonl")
        for split in SPLITS
    }
    linkage_rows = read_jsonl(linkage_dir / "imcs_dialogue_metadata.jsonl")
    duplicate_audit = read_json(report_dir / "DUPLICATE_AUDIT.json")
    tokenizer_audit = read_json(report_dir / "TOKENIZER_ALIGNMENT_AUDIT.json")
    preprocessing_audit = read_json(report_dir / "PREPROCESSING_AUDIT.json")
    dataset_manifest = read_json(processed_dir / "manifest.json")
    label_map = read_json(bio_dir / "label_map.json")
    duplicate_semantic_reviews = read_jsonl(
        report_dir / "DUPLICATE_SEMANTIC_REVIEW.jsonl"
    )
    duplicate_review_queue = read_jsonl(
        report_dir / "DUPLICATE_REVIEW_QUEUE.jsonl"
    )
    duplicate_assignments = read_jsonl(
        report_dir / "DUPLICATE_ASSIGNMENTS.jsonl"
    )

    all_processed = [row for split in SPLITS for row in processed[split]]
    all_char = [row for split in SPLITS for row in char_bio[split]]
    all_bert = [row for split in SPLITS for row in bert_bio[split]]
    all_context = [row for split in SPLITS for row in span_context[split]]
    label_ids = label_map["label_ids"]
    ignore_label_id = label_map["ignore_label_id"]

    char_length_mismatches = [
        row["id"]
        for row in all_char
        if len(row["text"]) != len(row["tokens"])
        or len(row["text"]) != len(row["bio_labels"])
        or len(row["text"]) != len(row["bio_label_ids"])
    ]
    token_length_mismatches = [
        row["id"]
        for row in all_bert
        if len(row["input_tokens"]) != len(row["bio_labels"])
        or len(row["input_tokens"]) != len(row["bio_label_ids"])
        or len(row["input_tokens"]) != len(row["token_loss_mask"])
        or len(row["input_tokens"]) != len(row["input_token_offsets"])
        or len(row["input_tokens"]) != len(row["special_tokens_mask"])
    ]
    illegal_char_labels = [
        row["id"]
        for row in all_char
        if any(label not in ALLOWED_BIO for label in row["bio_labels"])
    ]
    illegal_token_labels = [
        row["id"]
        for row in all_bert
        if any(label not in ALLOWED_BIO for label in row["bio_labels"])
    ]
    char_derivation_failures: list[str] = []
    manual_o_span_failures: list[str] = []
    records_without_spans = 0
    records_without_spans_with_non_o = 0
    for row in all_char:
        expected_labels = ["O"] * len(row["text"])
        for span in row["spans"]:
            start = span["start"]
            end = span["end"]
            if end <= start or start < 0 or end > len(expected_labels):
                char_derivation_failures.append(row["id"])
                break
            expected_labels[start] = f"B-{span['entity_type']}"
            for index in range(start + 1, end):
                expected_labels[index] = f"I-{span['entity_type']}"
        else:
            if row["bio_labels"] != expected_labels:
                char_derivation_failures.append(row["id"])

        if any(span["entity_type"] == "O" for span in row["spans"]):
            manual_o_span_failures.append(row["id"])
        if not row["spans"]:
            records_without_spans += 1
            if any(label != "O" for label in row["bio_labels"]):
                records_without_spans_with_non_o += 1

    special_token_failures: list[str] = []
    boundary_crossing_failures: list[str] = []
    ordinary_token_supervision_failures: list[str] = []
    for row in all_bert:
        boundary_indices = {
            index
            for alignment in row["span_alignments"]
            for index in alignment["boundary_crossing_token_indices"]
        }
        for index, is_special in enumerate(row["special_tokens_mask"]):
            label_id = row["bio_label_ids"][index]
            loss_mask = row["token_loss_mask"][index]
            if is_special:
                if label_id != ignore_label_id or loss_mask != 0:
                    special_token_failures.append(row["id"])
            elif index in boundary_indices:
                if label_id != ignore_label_id or loss_mask != 0:
                    boundary_crossing_failures.append(row["id"])
            else:
                expected_label_id = label_ids[row["bio_labels"][index]]
                if label_id != expected_label_id or loss_mask != 1:
                    ordinary_token_supervision_failures.append(row["id"])

    special_token_failures = sorted(set(special_token_failures))
    boundary_crossing_failures = sorted(set(boundary_crossing_failures))
    ordinary_token_supervision_failures = sorted(
        set(ordinary_token_supervision_failures)
    )
    partial_alignments = [
        {
            "id": row["id"],
            "final_split": row["final_split"],
            "span": alignment,
        }
        for row in all_bert
        for alignment in row["span_alignments"]
        if alignment["status"] == "partial"
    ]
    missing_alignments = [
        {
            "id": row["id"],
            "final_split": row["final_split"],
            "span": alignment,
        }
        for row in all_bert
        for alignment in row["span_alignments"]
        if alignment["status"] == "missing_token_alignment"
    ]
    over_512 = [row["id"] for row in all_bert if row["over_512"]]
    maximum_input_length = max(
        row["input_length_with_special_tokens"] for row in all_bert
    )
    truncated_spans = [
        row["id"] for row in all_bert if row["truncated_span_count"] > 0
    ]

    forbidden_fields = sorted(
        {
            field
            for row in all_processed
            for field in FORBIDDEN_MODEL_FIELDS.intersection(row)
        }
    )
    missing_required_fields = sorted(
        {
            field
            for row in all_processed
            for field in REQUIRED_MODEL_FIELDS - set(row)
        }
    )
    source_split_records = sum("source_split" in row for row in all_processed)
    split_alias_failures = sum(
        row["final_split"] != split or row["split"] != split
        for split in SPLITS
        for row in processed[split]
    )
    label_status_failures = sum(
        row["label_status"] != "single_annotator_manually_verified_labels"
        or row["human_gold"] is not False
        for row in all_processed
    )
    span_context_expected = sum(len(row["spans"]) for row in all_processed)
    linkage_missing_diagnosis = sum(not row.get("diagnosis") for row in linkage_rows)
    linkage_source_records = sum(
        row["reviewed_patient_record_count"] for row in linkage_rows
    )
    linkage_imcs_records = sum(
        row["dataset_source"] == "IMCS21" for row in all_processed
    )
    context_previous_missing = sum(row["previous_turn"] is None for row in all_context)
    context_next_missing = sum(row["next_turn"] is None for row in all_context)

    word_count_by_split = {
        split: sum(len(row["text"]) for row in processed[split])
        for split in SPLITS
    }
    o_ratio_by_split = {}
    o_count_by_split = {}
    for split in SPLITS:
        split_char_rows = char_bio[split]
        total = sum(len(row["text"]) for row in split_char_rows)
        o_count = sum(
            label == "O"
            for row in split_char_rows
            for label in row["bio_labels"]
        )
        o_count_by_split[split] = o_count
        o_ratio_by_split[split] = round(o_count / total, 6) if total else None

    short_rate_by_split = {
        split: round(
            sum(len(row["text"]) <= 10 for row in processed[split])
            / len(processed[split]),
            6,
        )
        for split in SPLITS
    }
    remedi_suffix_records = sum(
        row.get("is_remedi_demographic_suffix") is True
        for row in all_processed
    )

    docs = {
        "data_dictionary": project_root / "00_manifest" / "DATA_DICTIONARY.md",
        "provenance_and_license": (
            project_root / "00_manifest" / "PROVENANCE_AND_LICENSE.md"
        ),
        "preprocessing_report": (
            report_dir / "PREPROCESSING_REPORT_CN.md"
        ),
        "duplicate_semantic_review": (
            report_dir / "DUPLICATE_SEMANTIC_REVIEW_CN.md"
        ),
    }
    docs_present = {name: path.exists() for name, path in docs.items()}

    normalized = duplicate_audit["normalized_duplicates"]
    near = duplicate_audit["near_duplicates"]
    semantic_review_ledger_ids = {
        row.get("risk_id") for row in duplicate_semantic_reviews
    }
    known_semantic_review_ids = {
        row.get("risk_id") for row in duplicate_review_queue
    }
    current_semantic_review_ids = {
        row.get("risk_id")
        for row in duplicate_review_queue
        if row.get("semantic_review_required") is True
    }
    unresolved_semantic_review_ids = {
        row.get("risk_id")
        for row in duplicate_review_queue
        if row.get("review_required") is True
    }
    missing_semantic_review_ids = (
        current_semantic_review_ids - semantic_review_ledger_ids
    )
    unknown_semantic_review_ids = (
        semantic_review_ledger_ids - known_semantic_review_ids
    )
    historical_semantic_review_ids = (
        semantic_review_ledger_ids - current_semantic_review_ids
    )
    unresolved_ledger_ids = {
        row.get("risk_id")
        for row in duplicate_semantic_reviews
        if row.get("review_status") != "resolved"
    }
    duplicate_assignment_record_ids = {
        row.get("record_id") for row in duplicate_assignments
    }
    checks = {
        "processed_rows": {
            "status": status(
                sum(len(rows) for rows in processed.values())
                == dataset_manifest["totals"]["records"]
            ),
            "observed": sum(len(rows) for rows in processed.values()),
            "expected": dataset_manifest["totals"]["records"],
        },
        "required_model_fields": {
            "status": status(not missing_required_fields),
            "missing": missing_required_fields,
        },
        "source_split_removed": {
            "status": status(source_split_records == 0),
            "records_containing_removed_field": source_split_records,
        },
        "split_alias": {
            "status": status(split_alias_failures == 0),
            "mismatches": split_alias_failures,
        },
        "disease_fields_absent_from_model_rows": {
            "status": status(not forbidden_fields),
            "forbidden_fields_found": forbidden_fields,
        },
        "label_status_contract": {
            "status": status(label_status_failures == 0),
            "mismatches": label_status_failures,
        },
        "character_bio_length": {
            "status": status(not char_length_mismatches),
            "mismatches": len(char_length_mismatches),
        },
        "character_bio_labels": {
            "status": status(not illegal_char_labels),
            "illegal_label_rows": len(illegal_char_labels),
        },
        "wordpiece_bio_length": {
            "status": status(not token_length_mismatches),
            "mismatches": len(token_length_mismatches),
        },
        "wordpiece_bio_labels": {
            "status": status(not illegal_token_labels),
            "illegal_label_rows": len(illegal_token_labels),
        },
        "o_labels_are_derived_from_reviewed_spans": {
            "status": status(
                not char_derivation_failures
                and not manual_o_span_failures
                and records_without_spans_with_non_o == 0
            ),
            "derivation_mismatch_rows": len(char_derivation_failures),
            "manual_o_span_rows": len(manual_o_span_failures),
            "reviewed_records_without_spans": records_without_spans,
            "records_without_spans_containing_non_o": (
                records_without_spans_with_non_o
            ),
            "policy": (
                "The manual sidecar stores positive IPI spans only. O is "
                "derived as the complement of reviewed spans. spans=[] means "
                "the sentence was reviewed and contains no IPI."
            ),
        },
        "special_token_supervision": {
            "status": status(not special_token_failures),
            "failed_rows": len(special_token_failures),
            "expected_label_id": ignore_label_id,
            "expected_loss_mask": 0,
        },
        "boundary_crossing_token_supervision": {
            "status": status(not boundary_crossing_failures),
            "failed_rows": len(boundary_crossing_failures),
            "expected_label_id": ignore_label_id,
            "expected_loss_mask": 0,
        },
        "ordinary_wordpiece_supervision": {
            "status": status(not ordinary_token_supervision_failures),
            "failed_rows": len(ordinary_token_supervision_failures),
            "expected_loss_mask": 1,
        },
        "over_512": {
            "status": status(not over_512),
            "records": len(over_512),
            "maximum_input_length": maximum_input_length,
        },
        "truncated_spans": {
            "status": status(not truncated_spans),
            "records": len(truncated_spans),
        },
        "missing_token_alignment": {
            "status": status(not missing_alignments),
            "spans": len(missing_alignments),
        },
        "partial_token_alignment": {
            "status": status(not partial_alignments, warn=True),
            "spans": len(partial_alignments),
            "details": partial_alignments,
            "interpretation": (
                "The source sentence is preserved. One WordPiece token crosses "
                "the reviewed character boundary, so token-level training must "
                "use an explicit subword policy."
            ),
        },
        "span_context_rows": {
            "status": status(len(all_context) == span_context_expected),
            "observed": len(all_context),
            "expected": span_context_expected,
            "previous_turn_missing": context_previous_missing,
            "next_turn_missing": context_next_missing,
        },
        "imcs_linkage_metadata": {
            "status": status(
                not linkage_missing_diagnosis
                and linkage_source_records == linkage_imcs_records
            ),
            "dialogues": len(linkage_rows),
            "missing_primary_diagnosis": linkage_missing_diagnosis,
            "reviewed_records": linkage_source_records,
            "processed_imcs_records": linkage_imcs_records,
        },
        "exact_split_overlap": {
            "status": status(
                all(
                    details["id_overlap"] == 0
                    and details["text_overlap"] == 0
                    and details["dialogue_overlap"] == 0
                    for details in dataset_manifest["overlap"].values()
                )
            ),
            "overlap": dataset_manifest["overlap"],
        },
        "normalized_cross_split_duplicates": {
            "status": status(
                normalized["unresolved_cross_split_groups"] == 0
            ),
            "groups": normalized["cross_split_groups"],
            "resolved_groups": normalized["resolved_cross_split_groups"],
            "unresolved_groups": normalized[
                "unresolved_cross_split_groups"
            ],
            "affected_records": normalized["cross_split_affected_records"],
            "inconsistent_span_signature_groups": normalized[
                "cross_split_groups_with_inconsistent_span_signature"
            ],
            "policy": normalized["non_destructive_policy"],
            "review_queue": "04_audit_reports/DUPLICATE_REVIEW_QUEUE.jsonl",
        },
        "near_cross_split_duplicates": {
            "status": status(near["unresolved_cross_split_pairs"] == 0),
            "pairs": near["cross_split_pairs"],
            "resolved_pairs": (
                near["cross_split_pairs"]
                - near["unresolved_cross_split_pairs"]
            ),
            "unresolved_pairs": near["unresolved_cross_split_pairs"],
            "review_queue": "04_audit_reports/DUPLICATE_REVIEW_QUEUE.jsonl",
        },
        "duplicate_semantic_review": {
            "status": status(
                duplicate_audit["unresolved_duplicate_review_items"] == 0
                and not current_semantic_review_ids
                - semantic_review_ledger_ids
                and not semantic_review_ledger_ids
                - known_semantic_review_ids
                and not unresolved_semantic_review_ids
                and not unresolved_ledger_ids
            ),
            "ledger_rows": len(duplicate_semantic_reviews),
            "expected_review_items": duplicate_audit["semantic_review"][
                "expected_risk_items"
            ],
            "current_review_items": len(current_semantic_review_ids),
            "historical_completed_items": len(
                historical_semantic_review_ids
            ),
            "unresolved_items": duplicate_audit[
                "unresolved_duplicate_review_items"
            ],
            "unresolved_queue_ids": sorted(unresolved_semantic_review_ids),
            "unresolved_ledger_ids": sorted(unresolved_ledger_ids),
            "missing_ids": sorted(missing_semantic_review_ids),
            "unknown_ledger_ids": sorted(unknown_semantic_review_ids),
            "historical_completed_ids": sorted(
                historical_semantic_review_ids
            ),
            "policy": (
                "The immutable review ledger must cover every current "
                "semantic-review item. Completed historical adjudications may "
                "remain after a later label correction removes the original "
                "signature conflict. Unknown or unresolved IDs fail the check."
            ),
        },
        "duplicate_assignments": {
            "status": status(
                len(duplicate_assignments) == len(duplicate_assignment_record_ids)
            ),
            "rows": len(duplicate_assignments),
            "unique_record_ids": len(duplicate_assignment_record_ids),
            "output": "04_audit_reports/DUPLICATE_ASSIGNMENTS.jsonl",
        },
        "remedi_demographic_suffix": {
            "status": status(remedi_suffix_records == 0, warn=True),
            "records": remedi_suffix_records,
            "interpretation": (
                "Metadata-only source artifact; raw text and labels were not "
                "changed. Its effect must be considered in later analyses."
            ),
        },
        "class_balance": {
            "status": status(
                all(ratio is not None and ratio < 0.90 for ratio in o_ratio_by_split.values()),
                warn=True,
            ),
            "o_character_count": o_count_by_split,
            "o_character_ratio": o_ratio_by_split,
            "short_text_rate_le_10_chars": short_rate_by_split,
        },
        "documentation": {
            "status": status(all(docs_present.values())),
            "present": docs_present,
        },
    }

    failed = [name for name, value in checks.items() if value["status"] == "FAIL"]
    warnings = [name for name, value in checks.items() if value["status"] == "WARN"]
    review = {
        "artifact": "derived-data-review",
        "review_status": "PASS_WITH_WARNINGS" if not failed else "FAIL",
        "experiments_started": False,
        "summary": {
            "records": len(all_processed),
            "spans": span_context_expected,
            "unresolved_duplicate_review_items": duplicate_audit[
                "unresolved_duplicate_review_items"
            ],
            "failed_checks": failed,
            "warning_checks": warnings,
        },
        "counts": {
            "records_by_split": {
                split: len(processed[split]) for split in SPLITS
            },
            "spans_by_split": {
                split: sum(len(row["spans"]) for row in processed[split])
                for split in SPLITS
            },
            "characters_by_split": word_count_by_split,
            "span_context_by_split": {
                split: len(span_context[split]) for split in SPLITS
            },
            "imcs_linkage_dialogues_by_split": dict(
                sorted(Counter(row["final_split"] for row in linkage_rows).items())
            ),
        },
        "checks": checks,
        "interpretation": {
            "PASS": "Contract satisfied for the generated artifact.",
            "WARN": (
                "Known limitation or review item; it does not invalidate the "
                "raw text or reviewed span offsets, but must remain visible "
                "when designing later experiments."
            ),
            "FAIL": "Contract violation; do not proceed to experiments.",
        },
    }

    review_path = report_dir / "DERIVED_DATA_REVIEW.json"
    write_json(review_path, review)

    preprocessing_audit["audit"]["provenance_documented"] = docs_present[
        "provenance_and_license"
    ]
    preprocessing_audit["audit"]["data_dictionary_documented"] = docs_present[
        "data_dictionary"
    ]
    preprocessing_audit["audit"]["independent_derived_data_review_complete"] = True
    preprocessing_audit["derived_outputs"]["derived_data_review"] = {
        "path": str(review_path.relative_to(project_root)),
        "absolute_path": str(review_path),
    }
    preprocessing_audit["review"] = {
        "path": "04_audit_reports/DERIVED_DATA_REVIEW.json",
        "status": review["review_status"],
        "failed_checks": failed,
        "warning_checks": warnings,
        "experiments_started": False,
    }
    write_json(report_dir / "PREPROCESSING_AUDIT.json", preprocessing_audit)

    dataset_manifest["audit_sha256"] = sha256_file(
        report_dir / "PREPROCESSING_AUDIT.json"
    )
    dataset_manifest["review"] = {
        "path": "04_audit_reports/DERIVED_DATA_REVIEW.json",
        "status": review["review_status"],
        "failed_checks": failed,
        "warning_checks": warnings,
        "experiments_started": False,
    }
    write_json(processed_dir / "manifest.json", dataset_manifest)

    print(
        json.dumps(
            {
                "review_status": review["review_status"],
                "failed_checks": failed,
                "warning_checks": warnings,
                "review_path": str(review_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
