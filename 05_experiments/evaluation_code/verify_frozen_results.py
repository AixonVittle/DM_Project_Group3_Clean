"""Verify the frozen C2 test predictions without retraining or rerunning Test."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = Path(__file__).resolve().parent
if str(EVALUATION_DIR) not in sys.path:
    sys.path.insert(0, str(EVALUATION_DIR))

from evaluation import evaluate_predictions  # noqa: E402


EXPECTED = {
    "test_sha256": "e5592e55ae3950ffa7dcf3580a3782cdaf00f977ed5209c17f236556d19a1c76",
    "records": 13717,
    "gold_spans": 3517,
    "predicted_spans": 3470,
    "strict_f1": 0.9554887648490052,
    "precision": 0.9619596541786744,
    "recall": 0.9491043502985499,
    "macro_f1": 0.9226148448898849,
    "boundary_f1": 0.9626449119793903,
    "o_only_record_fpr": 0.003995278307454826,
}


def sha256_file(path: Path) -> str:
    """Hash a file in bounded chunks so large prediction files stay cheap."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load frozen JSONL records without silently skipping non-empty lines."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def close(actual: float, expected: float, tolerance: float = 1e-12) -> bool:
    """Compare recomputed and recorded metrics with strict tolerance."""
    return abs(actual - expected) <= tolerance


def main() -> int:
    """Re-hash frozen inputs, recompute metrics, and fail on any drift."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    test_path = PROJECT_ROOT / "02_processed_data" / "test.jsonl"
    prediction_path = (
        PROJECT_ROOT
        / "05_experiments"
        / "final_test_results_corrected_v2"
        / "predictions"
        / "C2_single_stage_test_predictions.jsonl"
    )
    summary_path = (
        PROJECT_ROOT
        / "05_experiments"
        / "final_test_results_corrected_v2"
        / "rq1_complete.json"
    )

    test_records = load_jsonl(test_path)
    prediction_rows = load_jsonl(prediction_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    test_by_id = {record["id"]: record for record in test_records}
    prediction_by_id = {record["id"]: record for record in prediction_rows}
    if len(test_by_id) != len(test_records):
        raise AssertionError("duplicate ids in Test")
    if len(prediction_by_id) != len(prediction_rows):
        raise AssertionError("duplicate ids in predictions")
    if set(test_by_id) != set(prediction_by_id):
        raise AssertionError("Test and prediction ids differ")
    for record_id, record in test_by_id.items():
        predicted = prediction_by_id[record_id]
        if record["text"] != predicted["text"]:
            raise AssertionError(f"text mismatch for {record_id}")
        gold_normalized = [
            {
                "start": span.get("start"),
                "end": span.get("end"),
                "entity_type": span.get("entity_type"),
            }
            for span in record.get("spans", [])
        ]
        prediction_gold_normalized = [
            {
                "start": span.get("start"),
                "end": span.get("end"),
                "entity_type": span.get("entity_type"),
            }
            for span in predicted.get("gold_spans", [])
        ]
        if gold_normalized != prediction_gold_normalized:
            raise AssertionError(f"gold span mismatch for {record_id}")

    metrics = evaluate_predictions(
        test_records,
        {
            record_id: row.get("predicted_spans", [])
            for record_id, row in prediction_by_id.items()
        },
    )
    frozen = summary["systems"]["C2_single_stage"]["overall"]

    checks = {
        "test_sha256": sha256_file(test_path) == EXPECTED["test_sha256"],
        "records": metrics["records"] == EXPECTED["records"],
        "gold_spans": metrics["reference_spans"] == EXPECTED["gold_spans"],
        "predicted_spans": metrics["predicted_spans"] == EXPECTED["predicted_spans"],
        "strict_f1": close(metrics["strict_typed"]["f1"], EXPECTED["strict_f1"]),
        "precision": close(metrics["strict_typed"]["precision"], EXPECTED["precision"]),
        "recall": close(metrics["strict_typed"]["recall"], EXPECTED["recall"]),
        "macro_f1": close(metrics["strict_typed"]["macro_f1"], EXPECTED["macro_f1"]),
        "boundary_f1": close(metrics["boundary_only"]["f1"], EXPECTED["boundary_f1"]),
        "o_only_record_fpr": close(
            metrics["o_only"]["record_false_positive_rate"],
            EXPECTED["o_only_record_fpr"],
        ),
        "summary_strict_f1": close(frozen["strict_typed"]["f1"], EXPECTED["strict_f1"]),
        "summary_predicted_spans": frozen["predicted_spans"] == EXPECTED["predicted_spans"],
    }
    result = {
        "artifact": "frozen-result-verification",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "recomputed": metrics,
        "frozen_summary": frozen,
        "test_sha256": sha256_file(test_path),
        "prediction_sha256": sha256_file(prediction_path),
        "rerun_performed": False,
        "retraining_performed": False,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
