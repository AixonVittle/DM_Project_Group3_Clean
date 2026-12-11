# Provenance, Licensing, and Scope

## Data Sources

1. IMCS21: Chinese medical consultation dialogue data, using the official `train/dev/test` splits.
2. ReMeDi: Chinese medical dialogue data, using its base dialogue records and demographic suffix information.
3. Manually reviewed spans: Project members reviewed each span against the original text and stored the results as single-annotator manually verified labels.

## Processing Principles

- The original text is not cleaned in ways that change character coordinates. Model inputs and manually annotated spans therefore use the same character coordinates.
- The original text is retained, and BIO labels are derived automatically from positive spans during export.
- The data splits follow the official source splits. The corrected test set only replaces labels and does not resample records.
- Duplicate texts are not removed, so the natural distribution is preserved. Cross-split duplicates are disclosed in the audit report.

## Licensing

The local IMCS21 materials do not state an explicit redistribution license.
The public release therefore preserves provider attribution and does not
relicense the upstream materials; users must follow the provider's terms.
ReMeDi is identified as MIT-licensed in its upstream README. This project does
not relicense either upstream dataset.

## Public Dataset Release

The project-generated reproducibility package is distributed as a GitHub
Release asset:

<https://github.com/AixonVittle/DM_Project_Group3_Clean/releases/tag/dataset-v1>

The release contains copies of the publicly distributed benchmark inputs,
frozen single-annotator IPI annotations, processed records, and derived
artifacts. It does not contain private hospital records, unpublished patient
documents, or real patient linkage keys. The archive includes a manifest and
per-file SHA-256 checksums. The code repository is kept lightweight by
distributing dialogue-bearing files through the release rather than committing
them directly to Git history.

## Scope

- The annotations are single-annotator manually reviewed labels, not a dual-annotator consistency gold standard or a clinician-adjudicated gold standard.
- Link analysis uses a fixed simulated candidate pool to illustrate record-linkage risk for the course project.
- This project does not claim to perform real-patient re-identification, production-grade anonymization, or clinical deployment validation.
