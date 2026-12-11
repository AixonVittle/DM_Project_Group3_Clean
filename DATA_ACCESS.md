# Data Access and Provenance

The project uses two Chinese medical dialogue sources. The local machine
artifacts are retained for reproducibility, but upstream terms continue to
apply.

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
Confirm the provider's terms before publishing or transferring the raw or
processed dialogue text outside the course environment.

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

The byte sizes and SHA-256 values for raw, processed, and derived files are
listed in:

```text
00_manifest/SOURCE_MANIFEST.json
```

Validate a file before replacing it:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\01_raw_inputs\ReMeDi\ReMeDi-base.json
```

## Annotation Scope

The frozen positive spans were reviewed by a single project annotator against
the original character coordinates. The `O` tags used by BIO models are
derived automatically from the complement of the reviewed spans. They are
not an independent manual annotation layer.
