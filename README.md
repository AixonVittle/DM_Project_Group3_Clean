# Group 3 Data Mining Project

This repository contains the source code, audit metadata, aggregate result
tables, and frozen result-verification evidence for the Group 3 Data Mining
project:

**Detecting Indirect Personal Identifiers in Chinese Medical Dialogs:
Spans, Linkage Risk, and Clustering**

The project studies five types of indirect personal identifier (IPI) spans:
`AGE`, `DURATION`, `REL_TIME`, `FAMILY`, and `OTHER_IPI`. It compares
traditional sequence and text baselines with Chinese pretrained language
models, analyzes repeated error patterns through clustering, and evaluates
record-linkage risk in a controlled simulated candidate pool.

## Primary Result

The primary detector is a fully fine-tuned `bert-base-chinese`
single-stage token-classification model (`C2_single_stage`).

| Metric | Corrected-v2 test result |
|---|---:|
| Strict typed span F1 | **0.955489** |
| Precision | **0.961960** |
| Recall | **0.949104** |
| Typed Macro-F1 | **0.922615** |
| Boundary-only F1 | **0.962645** |
| O-only record false-positive rate | **0.3995%** |

`DURATION` remains the weakest category. Most residual errors are associated
with span-boundary ambiguity, especially among `AGE`, `DURATION`, and
`REL_TIME`.

## Repository Layout

| Path | Content |
|---|---|
| `00_manifest/` | Data dictionary, provenance, protocol, and source manifest |
| `01_raw_inputs/` | Data-placement directory; third-party dialogue files are not redistributed |
| `02_processed_data/` | Data-placement directory; processed dialogue records are not redistributed |
| `03_preprocessing_code/` | Preprocessing, derivation, and audit code |
| `04_audit_reports/` | Selected non-sensitive label, tokenizer, duplicate, and distribution audits |
| `05_experiments/derived_*` | Derived-data code contract; dialogue-bearing files require local regeneration |
| `05_experiments/final_test_results_corrected_v2/` | Frozen final results |
| `05_experiments/evaluation_code/` | Shared evaluation, verification, and formal test code |
| `05_experiments/rq1_code/` | Classification experiment code |
| `05_experiments/rq2_code/` | Clustering experiment code |
| `05_experiments/rq3_code/` | Link-analysis experiment code |
| `external_models/` | Model-placement instructions; model weights are not included |

## Data Availability

The original and processed medical-dialogue records are deliberately excluded
from this public repository. The official IMCS21 repositories do not provide
an explicit redistribution license, and the ReMeDi records remain subject to
their upstream terms. `DATA_ACCESS.md` records the official sources and the
required local directory layout. Researchers who obtain the data under the
upstream terms can regenerate the derived files with the included code.

Aggregate metrics, result tables, audit metadata, and verification code are
included so that the reported conclusions can be inspected without publishing
patient-doctor dialogue text.

## Environment

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The pretrained model weights are not stored in this repository. Follow
`external_models/README.md` to restore the expected directory layout when
retraining is required.

## Self-Contained Tests

The formal test suite does not require licensed dialogue data or model weights:

```powershell
python -B -m unittest discover -s .\05_experiments\evaluation_code\tests -p "test_*.py" -v
```

The tests verify the typed/boundary/O-only evaluation contract, BIO decoding,
ID and duplicate checks, and compilation of every Python source file.

## Research Logbook

The consolidated English research and literature-search logbook is available
as a Markdown file in the public repository:

```text
00_manifest/Group3_Research_and_Literature_Logbook.md
```

The submission ZIP also contains the equivalent formatted Word document at
`05_Documentation/Group3_Research_and_Literature_Logbook.docx`. The logbook
records the supported research dates, evidence examined, sources selected, the
reason for each selection, the decision made, and the resulting artifact. It is
a version-based reconstruction and does not claim that every entry was written
in real time.

## Reproduce the Frozen Verification

Place the licensed source and processed files in the directory layout described
by `DATA_ACCESS.md`, then run:

The frozen result verification does not require retraining:

```powershell
python -X utf8 .\05_experiments\evaluation_code\verify_frozen_results.py
```

The expected verification record is:

```text
04_audit_reports/FROZEN_RESULT_VERIFICATION.json
```

## Data Sources and Licensing

The project uses IMCS21 and ReMeDi records under their upstream terms. The
local IMCS21 materials do not contain an explicit redistribution statement;
therefore, users must confirm the provider's terms before further
redistributing raw or processed medical dialogue records. ReMeDi is subject
to the terms in its upstream distribution.

Official source references and checksums are recorded in:

- `00_manifest/SOURCE_MANIFEST.json`
- `00_manifest/PROVENANCE_AND_LICENSE.md`
- `DATA_ACCESS.md`

No upstream dataset is relicensed by this repository.

## Evaluation Scope

- The official test result is `corrected-v2`: a post-hoc label-corrected
  evaluation, not a blind first-pass holdout.
- The annotations are single-annotator manually reviewed labels. They are not
  a dual-annotation agreement gold standard or a clinician-adjudicated gold
  standard.
- Link analysis uses a fixed simulated candidate pool and does not claim
  real-patient re-identification.
- No model checkpoint is included. Frozen predictions and the verification
  script are included for result auditing.

## Group

Group 3, Data Mining course project.
