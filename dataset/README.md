# Group 3 Data Mining Dataset Release

This archive contains the public benchmark datasets, frozen single-annotator
IPI annotations, processed records, and derived experiment files used by the
Group 3 Data Mining project.

**Project:** Detecting Indirect Personal Identifiers in Chinese Medical Dialogs:
Spans, Linkage Risk, and Clustering  
**Repository:** https://github.com/AixonVittle/DM_Project_Group3_Clean  
**Release tag:** `dataset-v1`  
**Archive date:** 2026-12-11  
**Files:** 41  
**Uncompressed size:** 347,060,270 bytes (330.98 MiB)

## Important data statement

This package contains copies of publicly distributed benchmark dialogue data
and project-generated derived artifacts. It does not contain private hospital
records, unpublished patient documents, or real patient linkage keys.

The upstream datasets are not relicensed by this project:

- **IMCS21** remains subject to the upstream provider's terms:
  <https://github.com/lemuria-wchen/imcs21>
- **ReMeDi** is identified as MIT-licensed in its upstream README:
  <https://arxiv.org/abs/2109.00430>

Users are responsible for following the upstream terms and citing the original
dataset papers.

## Archive layout

```text
raw/
  IMCS21/
  ReMeDi/
processed/
  train.jsonl
  dev.jsonl
  test.jsonl
annotations/
  FROZEN_SINGLE_ANNOTATOR_LABELS/
  TEST_LABEL_CORRECTIONS_V2.csv
derived/
  derived_bio/
  derived_context/
  derived_linkage/
  derived_test_corrected_v2/
manifests/
  course/
  project/
DATASET_MANIFEST.json
CHECKSUMS.sha256
README.md
```

## File counts by section

| Section | Files |
|---|---:|
| Raw benchmark inputs | 8 |
| Processed records | 3 |
| Frozen annotations | 6 |
| Derived experiment files | 17 |
| Provenance manifests | 7 |

## Evaluation note

The authoritative test evaluation is `corrected-v2`. It is a post-hoc
label-corrected evaluation, not a blind first-pass holdout. The annotation
files are single-annotator manually reviewed labels, not a dual-annotation or
clinician-adjudicated gold standard. Linkage experiments use a fixed simulated
candidate pool and do not claim real-patient re-identification.

## Integrity verification

Verify every extracted file against `CHECKSUMS.sha256`:

```powershell
Get-Content .\CHECKSUMS.sha256 | ForEach-Object {
    $hash, $path = $_ -split '  ', 2
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLower()
    if ($actual -ne $hash) { throw "Checksum mismatch: $path" }
}
```

The checksum and size of the release ZIP itself are reported in the GitHub
release description and in the repository dataset documentation.
