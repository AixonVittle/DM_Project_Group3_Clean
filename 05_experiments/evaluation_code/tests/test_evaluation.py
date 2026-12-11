"""Contract tests for the frozen character-span evaluation utilities.

These tests are intentionally data-free. They protect the metric definitions
used by the report without requiring the licensed IMCS21/ReMeDi datasets.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[1]
EVALUATION_DIR = SOURCE_ROOT / "evaluation"
if not (EVALUATION_DIR / "evaluation.py").is_file():
    EVALUATION_DIR = SOURCE_ROOT
sys.path.insert(0, str(EVALUATION_DIR))

from evaluation import (  # noqa: E402
    ENTITY_TYPES,
    Span,
    bio_labels_to_spans,
    class_confusion_rows,
    evaluate_by_partition,
    evaluate_predictions,
    flatten_metrics_row,
    make_per_class_rows,
    normalize_span,
    normalize_spans,
)


def age_record(record_id: str = "r1", source: str = "alpha") -> dict:
    """Return one minimal record with a two-character AGE span."""
    return {
        "id": record_id,
        "source": source,
        "text": "AGE 32 years",
        "spans": [{"start": 4, "end": 6, "entity_type": "AGE"}],
    }


class EvaluationContractTests(unittest.TestCase):
    """Exercise the public evaluation contract on minimal in-memory records."""

    def test_perfect_typed_span_has_unit_f1(self) -> None:
        records = [age_record()]
        predictions = {
            "r1": [{"start": 4, "end": 6, "entity_type": "AGE"}]
        }

        metrics = evaluate_predictions(records, predictions)

        self.assertEqual(metrics["strict_typed"]["tp"], 1)
        self.assertEqual(metrics["strict_typed"]["fp"], 0)
        self.assertEqual(metrics["strict_typed"]["fn"], 0)
        self.assertEqual(metrics["strict_typed"]["f1"], 1.0)

    def test_boundary_can_be_correct_when_type_is_wrong(self) -> None:
        records = [
            {
                "id": "r1",
                "text": "DURATION 3d",
                "spans": [
                    {"start": 9, "end": 11, "entity_type": "DURATION"}
                ],
            }
        ]
        predictions = {
            "r1": [{"start": 9, "end": 11, "entity_type": "AGE"}]
        }

        metrics = evaluate_predictions(records, predictions)

        self.assertEqual(metrics["boundary_only"]["f1"], 1.0)
        self.assertEqual(metrics["strict_typed"]["f1"], 0.0)
        self.assertEqual(
            metrics["error_analysis"]["boundary_correct_type_wrong"], 1
        )

    def test_o_only_record_false_positive_rate(self) -> None:
        records = [
            {"id": "o1", "text": "Doctor advised observation.", "spans": []},
            {"id": "o2", "text": "Please take rest.", "spans": []},
        ]
        predictions = {
            "o1": [{"start": 0, "end": 6, "entity_type": "OTHER_IPI"}],
            "o2": [],
        }

        metrics = evaluate_predictions(records, predictions)

        self.assertEqual(metrics["reference_o_only_records"], 2)
        self.assertEqual(metrics["o_only"]["false_positive_records"], 1)
        self.assertEqual(metrics["o_only"]["record_false_positive_rate"], 0.5)

    def test_same_offsets_in_two_records_are_two_true_positives(self) -> None:
        records = [age_record("r1"), age_record("r2")]
        predictions = {
            "r1": [{"start": 4, "end": 6, "entity_type": "AGE"}],
            "r2": [{"start": 4, "end": 6, "entity_type": "AGE"}],
        }

        metrics = evaluate_predictions(records, predictions)

        self.assertEqual(metrics["strict_typed"]["tp"], 2)
        self.assertEqual(metrics["strict_typed"]["f1"], 1.0)

    def test_bio_decoder_returns_half_open_character_spans(self) -> None:
        spans = bio_labels_to_spans(
            ["B-AGE", "I-AGE", "O", "B-FAMILY", "I-FAMILY"]
        )

        self.assertEqual(
            spans,
            [
                Span(start=0, end=2, entity_type="AGE"),
                Span(start=3, end=5, entity_type="FAMILY"),
            ],
        )

    def test_bio_decoder_rejects_orphan_and_mismatched_i_labels(self) -> None:
        invalid_sequences = [
            (["I-AGE"], "orphan"),
            (["B-AGE", "I-FAMILY"], "type-mismatched"),
            (["O", "I-DURATION"], "orphan"),
        ]
        for labels, reason in invalid_sequences:
            with self.subTest(labels=labels, reason=reason):
                with self.assertRaises(ValueError):
                    bio_labels_to_spans(labels)

    def test_duplicate_typed_spans_are_rejected(self) -> None:
        duplicate = {
            "start": 0,
            "end": 2,
            "entity_type": "AGE",
        }
        with self.assertRaisesRegex(ValueError, "duplicate typed spans"):
            normalize_spans([duplicate, duplicate])

    def test_prediction_and_reference_ids_must_match(self) -> None:
        records = [{"id": "r1", "text": "AGE 32 years", "spans": []}]
        with self.assertRaisesRegex(ValueError, "prediction id mismatch"):
            evaluate_predictions(records, {"r2": []})

    def test_normalize_span_rejects_boolean_and_non_integer_offsets(self) -> None:
        invalid = [
            {"start": True, "end": 2, "entity_type": "AGE"},
            {"start": 0, "end": False, "entity_type": "AGE"},
            {"start": "0", "end": 2, "entity_type": "AGE"},
            {"start": 0, "end": 2.0, "entity_type": "AGE"},
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_span(raw)

    def test_normalize_span_rejects_invalid_ranges_and_text_length(self) -> None:
        invalid = [
            {"start": -1, "end": 2, "entity_type": "AGE"},
            {"start": 2, "end": 2, "entity_type": "AGE"},
            {"start": 3, "end": 2, "entity_type": "AGE"},
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    normalize_span(raw)
        with self.assertRaisesRegex(ValueError, "beyond text length"):
            normalize_span(
                {"start": 1, "end": 3, "entity_type": "AGE"},
                text_length=2,
            )

    def test_evaluation_rejects_overlapping_predicted_spans(self) -> None:
        records = [age_record()]
        predictions = {
            "r1": [
                {"start": 4, "end": 6, "entity_type": "AGE"},
                {"start": 5, "end": 6, "entity_type": "AGE"},
            ]
        }
        with self.assertRaisesRegex(ValueError, "overlapping spans"):
            evaluate_predictions(records, predictions)

    def test_absent_class_contributes_zero_to_macro_f1(self) -> None:
        metrics = evaluate_predictions(
            [age_record()],
            {"r1": [{"start": 4, "end": 6, "entity_type": "AGE"}]},
        )

        self.assertEqual(metrics["strict_typed"]["macro_f1"], 1.0 / len(ENTITY_TYPES))
        self.assertEqual(metrics["strict_typed"]["macro_f1_present_types"], 1.0)
        for entity_type in ENTITY_TYPES:
            if entity_type == "AGE":
                continue
            self.assertEqual(
                metrics["strict_typed"]["per_class"][entity_type]["f1"],
                0.0,
            )

    def test_flatten_metrics_row_preserves_core_metrics(self) -> None:
        metrics = evaluate_predictions(
            [age_record()],
            {"r1": [{"start": 4, "end": 6, "entity_type": "AGE"}]},
        )
        row = flatten_metrics_row(
            metrics,
            baseline_id="unit",
            task_scope="test",
            split="test",
        )

        self.assertEqual(row["records"], 1)
        self.assertEqual(row["reference_spans"], 1)
        self.assertEqual(row["strict_tp"], 1)
        self.assertEqual(row["strict_f1"], 1.0)
        self.assertEqual(row["boundary_f1"], 1.0)
        self.assertEqual(row["typed_span_macro_f1"], 0.2)
        self.assertIn("o_only_record_false_positive_rate", row)
        self.assertIn("boundary_correct_type_wrong", row)

    def test_per_class_rows_return_exactly_five_categories(self) -> None:
        metrics = evaluate_predictions(
            [age_record()],
            {"r1": [{"start": 4, "end": 6, "entity_type": "AGE"}]},
        )
        rows = make_per_class_rows(
            metrics,
            baseline_id="unit",
            task_scope="test",
            split="test",
        )

        self.assertEqual(len(rows), 5)
        self.assertEqual(
            {row["entity_type"] for row in rows},
            set(ENTITY_TYPES),
        )

    def test_confusion_rows_cover_all_twenty_five_category_pairs(self) -> None:
        records = [age_record()]
        predictions = {
            "r1": [{"start": 4, "end": 6, "entity_type": "DURATION"}]
        }
        rows = class_confusion_rows(records, predictions)

        self.assertEqual(len(rows), 25)
        confusion = {
            (row["reference_entity_type"], row["predicted_entity_type"]): row["count"]
            for row in rows
        }
        self.assertEqual(confusion[("AGE", "DURATION")], 1)
        self.assertEqual(sum(confusion.values()), 1)

    def test_evaluate_by_partition_uses_disjoint_subsets(self) -> None:
        records = [age_record("r1", "alpha"), age_record("r2", "beta")]
        predictions = {
            "r1": [{"start": 4, "end": 6, "entity_type": "AGE"}],
            "r2": [{"start": 4, "end": 6, "entity_type": "DURATION"}],
        }
        results = evaluate_by_partition(
            records,
            predictions,
            lambda record: str(record["source"]),
        )

        self.assertEqual(set(results), {"alpha", "beta"})
        self.assertEqual(results["alpha"]["records"], 1)
        self.assertEqual(results["alpha"]["strict_typed"]["f1"], 1.0)
        self.assertEqual(results["beta"]["strict_typed"]["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
