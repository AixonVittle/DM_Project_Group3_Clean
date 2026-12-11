# Data Access and Provenance

The complete public benchmark data, frozen annotations, processed records, and
derived files are available in the `dataset-v1` GitHub Release:

**https://github.com/AixonVittle/DM_Project_Group3_Clean/releases/tag/dataset-v1**

Direct asset:

**https://github.com/AixonVittle/DM_Project_Group3_Clean/releases/download/dataset-v1/DM_Project_Group3_Dataset.zip**

The archive contains publicly distributed benchmark dialogue data and
project-generated derived artifacts. It does not contain private hospital
records, unpublished patient documents, or real patient linkage keys. Upstream
terms continue to apply.

## Expected Local Layout

After extracting the archive into the repository root, the relevant layout is:

```text
01_raw_inputs/IMCS21/dataset/
01_raw_inputs/ReMeDi/
02_processed_data/
05_experiments/derived_bio/
05_experiments/derived_context/
05_experiments/derived_linkage/
05_experiments/derived_test_corrected_v2/
```

The archive itself uses the section names `raw/`, `processed/`, `annotations/`,
`derived/`, and `manifests/`. The repository's `README.md` and experiment code
describe the mapping between the released archive and the expected local
execution layout.

## IMCS21

- Official project page:
  <https://github.com/lemuria-wchen/imcs21>
- Clinical-domain project page:
  <https://github.com/lemuria-wchen/imcs21-cblue>
- Local files:
  - `01_raw_inputs/IMCS21/dataset/train.json`
  - `01_raw_inputs/IMCS21/dataset/dev.json`
  - `01_raw_inputs/IMCS21/dataset/test.json`
  - `01_raw_inputs/IMCS21/dataset/symptom_norm.csv`

The local IMCS21 materials do not state an explicit redistribution license.
The dataset release preserves attribution and does not relicense the materials;
users must confirm and follow the provider's terms.

## ReMeDi

- Paper: <https://arxiv.org/abs/2109.00430>
- Upstream distribution:
  <https://drive.google.com/drive/folders/1nxVEci21eU5KSejiWM4fwRlRELvkncpe?usp=sharing>
- Local base file:
  - `01_raw_inputs/ReMeDi/ReMeDi-base.json`
- Local upstream notes:
  - `01_raw_inputs/ReMeDi/ReMeDi-README.md`

ReMeDi is subject to its upstream distribution terms. This project does not
relicense the source data.

## Integrity

The release archive has the following integrity record:

```text
File:    DM_Project_Group3_Dataset.zip
Bytes:   44,194,687
SHA-256: 9f9e9ccd3d77d782c5ca5a74539f3580e77c6e2664b1848ffa6cec636c88b749
```

Per-file byte sizes and SHA-256 values are listed in
`dataset/CHECKSUMS.sha256`, `dataset/DATASET_MANIFEST.json`, and
`00_manifest/SOURCE_MANIFEST.json`.

Validate a file before replacing it:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\01_raw_inputs\ReMeDi\ReMeDi-base.json
```

## Annotation Scope

The frozen positive spans were reviewed by a single project annotator against
the original character coordinates. The `O` tags used by BIO models are
derived automatically from the complement of the reviewed spans. They are
not an independent manual annotation layer.
