# Code and Test Guide

## Purpose

This guide explains how the Group 3 submission is organized, which tests can
run without licensed medical-dialogue data, and how to perform the frozen-result
verification in the public repository. The submitted package is a lightweight
artifact: it contains source code, aggregate results, audit evidence, figures,
and documentation, but not the licensed dialogue records or model weights.

## Package Layout

| Path | Contents |
|---|---|
| `00_Report/` | Final Group 3 report |
| `01_Presentation/` | Group 3 presentation |
| `02_Final_Results/` | Aggregate corrected-v2 metrics, final tables, and non-identifying RQ1-RQ3 outputs |
| `03_Source_Code/` | Preprocessing, classification, clustering, linkage, evaluation, and formal tests |
| `04_Audit_Evidence/` | Label-correction, tokenizer, duplicate, preprocessing, and frozen-result audits |
| `05_Documentation/` | Data dictionary, provenance, logbook, protocol, requirements, and this guide |
| `06_Figures/` | Final report figures |

## Lightweight Tests

The formal tests in `03_Source_Code/tests/` are data-free. They do not require
IMCS21, ReMeDi, BERT weights, MedBERT weights, a GPU, or network access. They
check the public evaluation contract and confirm that every distributed Python
source file compiles.

Run the package tests from the submission root:

```powershell
cd .\DM_Project_Group3
python -B -m unittest discover -s .\03_Source_Code\tests -p "test_*.py" -v
```

Expected result:

```text
Ran 23 tests
OK
```

The `-B` flag prevents Python from writing `__pycache__` or `.pyc` files into
the submission package.

The 23 tests comprise:

- 16 evaluation-contract tests;
- 6 package-integrity tests; and
- 1 compilation test over all submitted Python sources.

Run the repository-safe subset from the public repository mirror:

```powershell
cd .\DM_Project_Group3_Repository
python -B -m unittest discover -s .\05_experiments\evaluation_code\tests -p "test_*.py" -v
```

Expected result:

```text
Ran 17 tests
OK
```

The repository subset contains the 16 data-free evaluation-contract tests and
one repository-wide syntax-compilation test. Package-integrity tests are
submission-only checks because they require the formal `DM_Project_Group3`
submission layout.

Across the formal package and repository tests, the suite covers:

1. Exact typed Span F1 for a perfect prediction.
2. Boundary-only correctness when the predicted category is wrong.
3. O-only record false-positive rate.
4. Independent counting of identical offsets in different records.
5. Half-open character-span decoding from BIO labels.
6. Rejection of orphan and type-mismatched `I-*` labels.
7. Rejection of duplicate typed spans.
8. Rejection of prediction/reference ID mismatches.
9. Package structure and the required public-repository pointer.
10. Absence of generated caches, logs, backups, model weights, and raw dialogue paths.
11. Formal English documents without unintended Chinese text.
12. Purpose-level docstrings for every distributed non-test Python function.
13. Syntax compilation of all submitted Python sources without bytecode output.

## Full Frozen-Result Verification

The full verification requires the repository directory layout and the
licensed source and processed files described in `DATA_ACCESS.md`. It does not
retrain a model. Place the required artifacts in the expected locations and run:

```powershell
cd .\DM_Project_Group3_Repository
python -B .\05_experiments\evaluation_code\verify_frozen_results.py
```

Expected aggregate values:

| Item | Expected value |
|---|---:|
| Records | 13,717 |
| Reference spans | 3,517 |
| Predicted spans | 3,470 |
| Strict typed Span F1 | 0.9554887648490052 |
| Precision | 0.9619596541786744 |
| Recall | 0.9491043502985499 |
| Typed Macro-F1 | 0.9226148448898849 |
| Boundary-only F1 | 0.9626449119793903 |
| O-only record false-positive rate | 0.003995278307454826 |

The verification record is stored in
`04_audit_reports/FROZEN_RESULT_VERIFICATION.json`.

## Label and Offset Contracts

### Character BIO

Character-level BIO is derived from the reviewed positive spans. Every
character position receives `B-<TYPE>`, `I-<TYPE>`, or `O`; `O` is produced by
the complement of reviewed positive spans rather than entered as a manual
positive annotation. These labels preserve the original character offsets.

### WordPiece BIO

WordPiece labels are aligned to tokenizer offsets for transformer training.
Special tokens are ignored with label ID `-100`. A token that partially overlaps
a reviewed Span is handled by the audited alignment policy; the tokenizer audit
records exact, partial, ignored-boundary, missing, and truncated alignments.

### Half-Open Offsets

All character spans use half-open intervals `[start, end)`. The character at
`start` is included, while the character at `end` is excluded. Span text is
validated against `text[start:end]` before a record enters training or
evaluation.

### Token Limit

Character-level span evaluation is not limited to 512 tokens. The 512-token
check applies to transformer model input after tokenization. The tokenizer audit
reports over-limit records and partial WordPiece alignments; it does not silently
change gold character boundaries.

## Evaluation Scope

The official result is **corrected-v2**: a post-hoc label-corrected evaluation.
It is not described as a blind first-pass holdout. The annotations are
single-annotator manually reviewed labels, not dual-annotator or
clinician-adjudicated gold labels. Link analysis uses a fixed simulated
candidate pool and does not claim real-patient re-identification.

The sealed test split is not used for model selection. The report distinguishes
Dev model-selection evidence from the corrected-v2 test evaluation.

## Data and Model Assumptions

- IMCS21 and ReMeDi are obtained under their upstream terms and are not
  duplicated in the lightweight submission ZIP.
- Dialogue-bearing files are distributed through the `dataset-v1` Release
  asset so that the code repository remains lightweight; model checkpoints are
  excluded because of their size.
- The expected model directories are documented in
  `05_Documentation/external_models_README.md`.
- Aggregate metrics and audit metadata are included so the reported conclusions
  can be inspected without committing dialogue text directly to the repository
  history.

## Reproducibility Boundary

The lightweight tests verify the evaluation contract and source syntax. They do
not re-run preprocessing, retrain models, or recreate the report figures. A full
reproduction requires the released benchmark datasets, pretrained model
weights, and the directory layout documented in the repository. The frozen
verification checks the submitted predictions and aggregate metrics against
the recorded expected values.
