# Data Dictionary

## Record Granularity

The unit of model training and evaluation is one consultation utterance. Each record retains the original text and positive IPI spans represented by character-level half-open offsets `[start, end)`. A dialogue consists of multiple utterances sharing the same `dialogue_id`.

## Core Fields

| Field | Meaning |
|---|---|
| `id` | Utterance-level unique identifier in the form `dialogue_id:turn_id` |
| `dialogue_id` | Dialogue identifier |
| `split` / `final_split` | Current data split |
| `dataset_source` | `IMCS21` or `ReMeDi` |
| `speaker` | Speaker role |
| `text` | Original consultation text |
| `text_sha256` | Hash of the original text |
| `spans` | List of manually reviewed positive spans |
| `span.start` / `span.end` | Unicode character offsets with a half-open interval |
| `span.entity_type` | `AGE`, `DURATION`, `REL_TIME`, `FAMILY`, or `OTHER_IPI` |
| `label_status` | Annotation status |
| `human_reviewed` | Whether the record received manual review |
| `training_ready` | Whether the record satisfies the training-input requirements |

## Five Label Categories

| Label | Typical content | Boundary principle |
|---|---|---|
| `AGE` | Age or age in months | Keep the complete numeric expression together with its age unit |
| `DURATION` | Disease course or elapsed duration | Keep the complete numeric expression together with its time unit |
| `REL_TIME` | Relative time references such as today, yesterday, or last week | Keep the complete time-referring phrase |
| `FAMILY` | Family-relation terms such as baby, child, or mother | Keep the relation term used to refer to an individual |
| `OTHER_IPI` | Region, occupation, workplace, or another indirect identifier | Keep the minimal complete semantic unit |

The `O` label is not written character by character in the manual annotation file. It is derived automatically as the complement of reviewed positive spans. This prevents sentences without IPIs from being represented as empty or partially annotated records.

## Data Scale

| Split | Records | Spans | Records with spans | Records without spans |
|---|---:|---:|---:|---:|
| Train | 40,225 | 10,646 | 7,870 | 32,355 |
| Dev | 13,051 | 3,383 | 2,548 | 10,503 |
| Test | 13,717 | 3,517 | 2,704 | 11,013 |
| Total | 66,993 | 17,546 | 13,122 | 53,871 |

## Test Protocol

The test split uses `corrected-v2`. The old test split was replaced after the label audit, and its results are no longer reported as official results. The corrected version is the first valid official test run, but the test data had been inspected before correction. It must therefore be reported as a non-blind, post-hoc label-corrected evaluation.
