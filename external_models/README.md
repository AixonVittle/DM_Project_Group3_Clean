"""Run RQ3 patient--disease linkage analysis for Dev audit or sealed Test.

The experiment uses IMCS21 dialogue metadata and the frozen reviewed IPI spans.
Diagnosis fields are read only after the candidate ranking has been frozen.
The selected split is loaded explicitly. Test is reserved for the one-shot
final evaluation after the experiment protocol has been frozen.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from xml.sax.saxutils import escape

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = (
    PROJECT_ROOT / "05_experiments" / "derived_linkage" / "imcs_dialogue_metadata.jsonl"
)
PROCESSED_PATHS = {
    "dev": PROJECT_ROOT / "02_processed_data" / "dev.jsonl",
    "test": PROJECT_ROOT / "02_processed_data" / "test.jsonl",
}
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "05_experiments" / "rq3_results"

LABELS = ("AGE", "DURATION", "REL_TIME", "FAMILY", "OTHER_IPI")
FIELD_COMBINATIONS = (
    ("AGE_ONLY", ("AGE",)),
    ("DURATION_ONLY", ("DURATION",)),
    ("REL_TIME_ONLY", ("REL_TIME",)),
    ("FAMILY_ONLY", ("FAMILY",)),
    ("OTHER_IPI_ONLY", ("OTHER_IPI",)),
    ("AGE_DURATION", ("AGE", "DURATION")),
    ("AGE_FAMILY", ("AGE", "FAMILY")),
    ("REL_TIME_DURATION", ("REL_TIME", "DURATION")),
    ("ALL_FIVE", LABELS),
)
LABEL_STATUS = "single_annotator_manually_verified_labels"


@dataclass(frozen=True)
class DialogueProfile:
    """Immutable per-dialogue IPI profile used by the linkage simulation."""

    dialogue_id: str
    disease: str
    reviewed_record_ids: tuple[str, ...]
    raw_by_field: Mapping[str, frozenset[str]]
    public_by_field: Mapping[str, frozenset[str]]

    @property
    def has_any_ipi(self) -> bool:
        """Return whether the dialogue has at least one reviewed IPI field."""
        return any(self.public_by_field[field] for field in LABELS)


def build_parser() -> argparse.ArgumentParser:
    """Define the RQ3 split, candidate-pool, and bootstrap settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--candidate-count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--random-repeats", type=int, default=50)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty UTF-8 JSONL object records."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def write_json(path: Path, value: Any) -> None:
    """Write a stable, human-readable UTF-8 JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write mapping rows as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write non-empty rows to a UTF-8 CSV file with a stable column union."""
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_int(*parts: object, seed: int = 42) -> int:
    """Derive a reproducible integer for deterministic shuffling and ties."""
    payload = "\x1f".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def normalized_raw(text: str) -> str:
    """Normalize a displayed IPI value for raw-token matching."""
    text = unicodedata.normalize("NFKC", text).strip().lower()
    return re.sub(r"\s+", "", text)


CHINESE_DIGITS = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
NUMBER_PATTERN = r"(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百半]+)"
QUANTITY_PATTERN = re.compile(
    rf"({NUMBER_PATTERN})(周岁|岁|个月|月|星期|周|天|日|小时|分钟|年|次)"
)
UNIT_CANONICAL = {
    "周岁": "year",
    "岁": "year",
    "个月": "month",
    "月": "month",
    "星期": "week",
    "周": "week",
    "天": "day",
    "日": "day",
    "小时": "hour",
    "分钟": "minute",
    "年": "year",
    "次": "time",
}


def parse_number(raw: str) -> float | None:
    raw = raw.strip()
    if raw == "半":
        return 0.5
    if re.fullmatch(r"\d+(?:\.\d+)?", raw):
        return float(raw)
    if not raw or any(char not in CHINESE_DIGITS and char not in "十百" for char in raw):
        return None
    if "百" in raw:
        left, _, right = raw.partition("百")
        hundreds = parse_number(left) if left else 1.0
        if hundreds is None:
            return None
        remainder = parse_number(right) if right else 0.0
        if remainder is None:
            return None
        return hundreds * 100.0 + remainder
    if "十" in raw:
        left, _, right = raw.partition("十")
        tens = parse_number(left) if left else 1.0
        if tens is None:
            return None
        ones = parse_number(right) if right else 0.0
        if ones is None:
            return None
        return tens * 10.0 + ones
    values = [CHINESE_DIGITS[char] for char in raw if char in CHINESE_DIGITS]
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    return float("".join(str(value) for value in values))


def format_number(value: float) -> str:
    if math.isclose(value, round(value)):
        return str(int(round(value)))
    return f"{value:g}"


def quantity_tokens(text: str, prefix: str) -> frozenset[str]:
    tokens: list[str] = []
    for raw_number, raw_unit in QUANTITY_PATTERN.findall(text):
        value = parse_number(raw_number)
        if value is None:
            continue
        unit = UNIT_CANONICAL[raw_unit]
        if raw_unit in {"岁", "周岁"} and "半" in text:
            value += 0.5
        tokens.append(f"{prefix}_{unit}:{format_number(value)}")
    return frozenset(tokens)


REL_TIME_MAP = {
    "今天": "same_day",
    "今日": "same_day",
    "昨天": "previous_day",
    "昨日": "previous_day",
    "前天": "two_days_ago",
    "明天": "next_day",
    "后天": "two_days_ahead",
    "昨晚": "last_night",
    "昨天晚上": "last_night",
    "今早": "this_morning",
    "今天早上": "this_morning",
    "最近": "recently",
    "之前": "before",
    "以前": "before",
    "刚才": "just_now",
    "刚刚": "just_now",
    "现在": "now",
    "目前": "now",
}


def family_token(text: str) -> str:
    mappings = (
        (("女儿",), "daughter"),
        (("儿子",), "son"),
        (("老公", "丈夫"), "husband"),
        (("老婆", "妻子"), "wife"),
        (("妈妈", "母亲"), "mother"),
        (("爸爸", "父亲"), "father"),
        (("奶奶",), "grandmother"),
        (("爷爷",), "grandfather"),
        (("姥姥", "外婆"), "maternal_grandmother"),
        (("姥爷", "外公"), "maternal_grandfather"),
        (("宝宝", "孩子"), "child"),
        (("兄弟", "哥哥", "弟弟"), "brother"),
        (("姐妹", "姐姐", "妹妹"), "sister"),
    )
    for needles, token in mappings:
        if any(needle in text for needle in needles):
            return token
    return f"text:{text}"


def public_tokens(entity_type: str, span_text: str) -> frozenset[str]:
    """Map one reviewed span to leakage-resistant public category tokens."""
    text = normalized_raw(span_text)
    if entity_type == "AGE":
        tokens = quantity_tokens(text, "age")
        return tokens or frozenset({f"text:{text}"})
    if entity_type == "DURATION":
        tokens = quantity_tokens(text, "duration")
        return tokens or frozenset({f"text:{text}"})
    if entity_type == "REL_TIME":
        mapped = REL_TIME_MAP.get(text)
        return frozenset({mapped or f"text:{text}"})
    if entity_type == "FAMILY":
        return frozenset({family_token(text)})
    if entity_type == "OTHER_IPI":
        if text in {"男", "男性", "男孩"}:
            return frozenset({"gender:male"})
        if text in {"女", "女性", "女孩"}:
            return frozenset({"gender:female"})
        return frozenset({f"text:{text}"})
    raise ValueError(f"Unsupported entity_type: {entity_type}")


def build_profiles(
    metadata_rows: Sequence[Mapping[str, Any]],
    processed_rows: Sequence[Mapping[str, Any]],
    *,
    split: str,
) -> tuple[dict[str, DialogueProfile], dict[str, Any]]:
    """Build dialogue profiles while enforcing the diagnosis-target guard."""
    metadata_by_id: dict[str, Mapping[str, Any]] = {}
    for row in metadata_rows:
        dialogue_id = str(row["dialogue_id"])
        if dialogue_id in metadata_by_id:
            raise ValueError(f"Duplicate dialogue_id in metadata: {dialogue_id}")
        if str(row.get("final_split")) != split:
            raise ValueError(
                f"Metadata split mismatch for {dialogue_id}: "
                f"expected {split}"
            )
        if str(row.get("label_status")) != LABEL_STATUS:
            raise ValueError(f"Unexpected label_status for {dialogue_id}")
        if bool(row.get("human_gold")):
            raise ValueError(f"human_gold must remain false for {dialogue_id}")
        if not bool(row.get("disease_label_is_target_only")):
            raise ValueError(f"Diagnosis target-only guard missing for {dialogue_id}")
        metadata_by_id[dialogue_id] = row

    processed_by_dialogue: dict[str, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in processed_rows:
        if str(row.get("dataset_source")) != "IMCS21":
            continue
        if str(row.get("final_split")) != split:
            raise ValueError(
                f"Processed split mismatch for {row.get('id')}: "
                f"expected {split}"
            )
        dialogue_id = str(row["dialogue_id"])
        record_id = str(row["id"])
        if record_id in processed_by_dialogue[dialogue_id]:
            raise ValueError(f"Duplicate processed record id: {record_id}")
        processed_by_dialogue[dialogue_id][record_id] = row

    metadata_ids = set(metadata_by_id)
    processed_ids = set(processed_by_dialogue)
    if metadata_ids != processed_ids:
        raise ValueError(
            f"IMCS21 {split} metadata and processed dialogue sets differ: "
            f"metadata_only={len(metadata_ids - processed_ids)}, "
            f"processed_only={len(processed_ids - metadata_ids)}"
        )

    profiles: dict[str, DialogueProfile] = {}
    span_type_counts: Counter[str] = Counter()
    dialogue_type_counts: Counter[str] = Counter()
    span_count_distribution: Counter[int] = Counter()
    missing_reviewed_ids = 0
    extra_processed_ids = 0

    for dialogue_id, metadata in metadata_by_id.items():
        reviewed_ids = tuple(str(value) for value in metadata["reviewed_patient_record_ids"])
        reviewed_order = tuple(sorted(set(reviewed_ids)))
        local_records = processed_by_dialogue[dialogue_id]
        missing_reviewed_ids += len(set(reviewed_ids) - set(local_records))
        extra_processed_ids += len(set(local_records) - set(reviewed_ids))

        raw_sets: dict[str, set[str]] = {field: set() for field in LABELS}
        public_sets: dict[str, set[str]] = {field: set() for field in LABELS}
        span_count = 0
        dialogue_fields: set[str] = set()
        for record_id in reviewed_order:
            record = local_records.get(record_id)
            if record is None:
                continue
            if str(record.get("label_status")) != LABEL_STATUS:
                raise ValueError(f"Unexpected processed label_status for {record_id}")
            text = str(record["text"])
            for span in record.get("spans", []):
                entity_type = str(span["entity_type"])
                if entity_type not in LABELS:
                    raise ValueError(f"Unsupported label {entity_type} in {record_id}")
                start = int(span["start"])
                end = int(span["end"])
                span_text = str(span["span_text"])
                if text[start:end] != span_text:
                    raise ValueError(f"Span offset mismatch in {record_id}")
                raw_sets[entity_type].add(normalized_raw(span_text))
                public_sets[entity_type].update(
                    public_tokens(entity_type, span_text)
                )
                span_type_counts[entity_type] += 1
                dialogue_fields.add(entity_type)
                span_count += 1
        for entity_type in dialogue_fields:
            dialogue_type_counts[entity_type] += 1
        span_count_distribution[span_count] += 1
        profiles[dialogue_id] = DialogueProfile(
            dialogue_id=dialogue_id,
            disease=str(metadata["diagnosis"]),
            reviewed_record_ids=reviewed_order,
            raw_by_field={
                field: frozenset(values) for field, values in raw_sets.items()
            },
            public_by_field={
                field: frozenset(values) for field, values in public_sets.items()
            },
        )

    if missing_reviewed_ids or extra_processed_ids:
        raise ValueError(
            "Reviewed-record linkage audit failed: "
            f"missing_reviewed_ids={missing_reviewed_ids}, "
            f"extra_processed_ids={extra_processed_ids}"
        )

    all_keys = Counter(
        tuple(
            (field, tuple(sorted(profile.public_by_field[field])))
            for field in LABELS
        )
        for profile in profiles.values()
    )
    audit = {
        "artifact": f"rq3-{split}-linkage-audit",
        "split": split,
        "linkage_dialogues": len(metadata_ids),
        "processed_imcs_dialogues": len(processed_ids),
        "dialogue_intersection": len(metadata_ids & processed_ids),
        "dialogues_with_any_reviewed_ipi": sum(
            profile.has_any_ipi for profile in profiles.values()
        ),
        "dialogues_without_reviewed_ipi": sum(
            not profile.has_any_ipi for profile in profiles.values()
        ),
        "reviewed_span_count": sum(span_type_counts.values()),
        "span_type_counts": dict(sorted(span_type_counts.items())),
        "dialogue_type_counts": dict(sorted(dialogue_type_counts.items())),
        "span_count_distribution": {
            str(key): value for key, value in sorted(span_count_distribution.items())
        },
        "unique_public_profile_count_all_five": len(all_keys),
        "duplicate_public_profile_group_count": sum(
            count > 1 for count in all_keys.values()
        ),
        "missing_reviewed_record_ids": missing_reviewed_ids,
        "extra_processed_record_ids": extra_processed_ids,
        "diagnosis_used_for_scoring": False,
        "test_opened": split == "test",
        "checks_passed": True,
    }
    return profiles, audit


def make_candidate_pools(
    profiles: Mapping[str, DialogueProfile],
    *,
    candidate_count: int,
    seed: int,
) -> dict[str, tuple[str, ...]]:
    """Create deterministic pools containing the target and sampled controls.

    Each pool is built before ranking so its membership cannot adapt to the
    target's diagnosis or the eventual attack result.
    """

    if candidate_count < 2:
        raise ValueError("candidate_count must be at least 2")
    dialogue_ids = sorted(profiles)
    pools: dict[str, tuple[str, ...]] = {}
    for target_id in dialogue_ids:
        alternatives = [value for value in dialogue_ids if value != target_id]
        if candidate_count - 1 > len(alternatives):
            raise ValueError("candidate_count exceeds available split candidates")
        rng = random.Random(stable_int("candidate-pool", target_id, seed=seed))
        rng.shuffle(alternatives)
        pools[target_id] = (target_id, *alternatives[: candidate_count - 1])
    return pools


def set_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Return Jaccard similarity between two public token sets."""
    if not left:
        return 0.0
    if not right:
        return 0.0
    return len(left & right) / len(left | right)


def profile_score(
    target: DialogueProfile,
    candidate: DialogueProfile,
    fields: Sequence[str],
    *,
    public: bool,
) -> float:
    """Average per-active-field Jaccard similarity for one candidate."""
    attribute = "public_by_field" if public else "raw_by_field"
    target_map = getattr(target, attribute)
    candidate_map = getattr(candidate, attribute)
    active_fields = [field for field in fields if target_map[field]]
    if not active_fields:
        return 0.0
    return statistics.fmean(
        set_similarity(target_map[field], candidate_map[field])
        for field in active_fields
    )


def tied_rank(
    target_id: str,
    pool: Sequence[str],
    profiles: Mapping[str, DialogueProfile],
    fields: Sequence[str],
    *,
    public: bool,
    method: str,
    seed: int,
) -> list[tuple[str, float]]:
    """Rank a candidate pool with deterministic tie-breaking."""
    target = profiles[target_id]
    scored: list[tuple[float, int, str]] = []
    for candidate_id in pool:
        score = profile_score(
            target,
            profiles[candidate_id],
            fields,
            public=public,
        )
        tie = stable_int("ranking-tie", method, target_id, candidate_id, seed=seed)
        scored.append((score, tie, candidate_id))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(candidate_id, score) for score, _, candidate_id in scored]


def ranking_metrics(
    ranking: Sequence[str],
    *,
    true_candidate_id: str,
    target_disease: str,
    disease_by_id: Mapping[str, str],
) -> dict[str, float | int]:
    """Compute patient-rank and disease-vote outcomes for one ranking."""
    true_rank = ranking.index(true_candidate_id) + 1
    top_one_disease = disease_by_id[ranking[0]]
    top_five = list(ranking[:5])
    disease_counts = Counter(disease_by_id[candidate_id] for candidate_id in top_five)
    max_count = max(disease_counts.values())
    voted_disease = next(
        disease_by_id[candidate_id]
        for candidate_id in top_five
        if disease_counts[disease_by_id[candidate_id]] == max_count
    )
    return {
        "true_rank": true_rank,
        "patient_top1": float(true_rank == 1),
        "patient_top5": float(true_rank <= 5),
        "reciprocal_rank": 1.0 / true_rank,
        "disease_vote_top1": float(top_one_disease == target_disease),
        "disease_vote_top5": float(voted_disease == target_disease),
        "disease_any_top5": float(
            any(disease_by_id[candidate_id] == target_disease for candidate_id in top_five)
        ),
    }


def random_case_metrics(
    pools: Mapping[str, tuple[str, ...]],
    profiles: Mapping[str, DialogueProfile],
    *,
    seed: int,
    repeats: int,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Estimate random and majority-disease baselines for every target."""
    disease_by_id = {key: value.disease for key, value in profiles.items()}
    expected_by_target: dict[str, dict[str, float]] = {}
    majority_by_target: dict[str, float] = {}
    metric_names = (
        "patient_top1",
        "patient_top5",
        "reciprocal_rank",
        "disease_vote_top1",
        "disease_vote_top5",
        "disease_any_top5",
    )
    for target_id, pool in pools.items():
        sums = {name: 0.0 for name in metric_names}
        for repeat in range(repeats):
            ranking = list(pool)
            rng = random.Random(
                stable_int("random-ranking", target_id, repeat, seed=seed)
            )
            rng.shuffle(ranking)
            values = ranking_metrics(
                ranking,
                true_candidate_id=target_id,
                target_disease=profiles[target_id].disease,
                disease_by_id=disease_by_id,
            )
            for name in metric_names:
                sums[name] += float(values[name])
        expected_by_target[target_id] = {
            name: sums[name] / repeats for name in metric_names
        }
        disease_counts = Counter(disease_by_id[candidate_id] for candidate_id in pool)
        majority_by_target[target_id] = max(disease_counts.values()) / len(pool)
    return expected_by_target, majority_by_target


def eligible_targets(
    profiles: Mapping[str, DialogueProfile],
    fields: Sequence[str],
    *,
    require_any_ipi: bool,
) -> list[str]:
    """Return targets with at least one non-empty field in the ablation."""
    targets = []
    for dialogue_id, profile in profiles.items():
        if require_any_ipi and not profile.has_any_ipi:
            continue
        if any(profile.public_by_field[field] for field in fields):
            targets.append(dialogue_id)
    return sorted(targets)


def bootstrap_ci(
    values: Sequence[float],
    *,
    iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for a mean."""
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot bootstrap empty values")
    if array.size == 1 or np.allclose(array, array[0]):
        value = float(array[0])
        return value, value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(iterations, array.size))
    means = array[indices].mean(axis=1)
    lower, upper = np.percentile(means, [2.5, 97.5])
    return float(lower), float(upper)


def aggregate_method(
    *,
    method_id: str,
    method_type: str,
    combination: str,
    fields: Sequence[str],
    targets: Sequence[str],
    case_rows: Sequence[Mapping[str, Any]],
    random_expected: Mapping[str, Mapping[str, float]],
    majority_by_target: Mapping[str, float],
    bootstrap_iterations: int,
    seed: int,
) -> dict[str, Any]:
    """Aggregate case-level linkage outcomes into one method row."""
    if len(targets) != len(case_rows):
        raise ValueError("Method target/case count mismatch")
    metric_names = (
        "patient_top1",
        "patient_top5",
        "reciprocal_rank",
        "disease_vote_top1",
        "disease_vote_top5",
        "disease_any_top5",
    )
    arrays = {
        name: np.asarray([float(row[name]) for row in case_rows], dtype=np.float64)
        for name in metric_names
    }
    random_arrays = {
        name: np.asarray(
            [float(random_expected[target_id][name]) for target_id in targets],
            dtype=np.float64,
        )
        for name in metric_names
    }
    majority = np.asarray(
        [float(majority_by_target[target_id]) for target_id in targets],
        dtype=np.float64,
    )
    advantage_arrays = {
        "patient_top1_advantage_over_random": arrays["patient_top1"]
        - random_arrays["patient_top1"],
        "patient_top5_advantage_over_random": arrays["patient_top5"]
        - random_arrays["patient_top5"],
        "mrr_advantage_over_random": arrays["reciprocal_rank"]
        - random_arrays["reciprocal_rank"],
        "disease_vote_top1_advantage_over_random": arrays["disease_vote_top1"]
        - random_arrays["disease_vote_top1"],
        "disease_vote_top5_advantage_over_random": arrays["disease_vote_top5"]
        - random_arrays["disease_vote_top5"],
        "disease_vote_top1_advantage_over_majority": arrays["disease_vote_top1"]
        - majority,
        "disease_vote_top5_advantage_over_majority": arrays["disease_vote_top5"]
        - majority,
    }

    row: dict[str, Any] = {
        "method_id": method_id,
        "method_type": method_type,
        "combination": combination,
        "fields": "+".join(fields),
        "n_cases": len(targets),
    }
    for name in metric_names:
        row[name] = float(arrays[name].mean())
    row["disease_majority_chance"] = float(majority.mean())
    for name, values in advantage_arrays.items():
        row[name] = float(values.mean())

    ci_names = (
        "patient_top1",
        "patient_top5",
        "reciprocal_rank",
        "disease_vote_top1",
        "disease_vote_top5",
        "patient_top1_advantage_over_random",
        "disease_vote_top1_advantage_over_random",
    )
    for index, name in enumerate(ci_names):
        values = advantage_arrays[name] if name in advantage_arrays else arrays[name]
        lower, upper = bootstrap_ci(
            values,
            iterations=bootstrap_iterations,
            seed=stable_int("bootstrap", method_id, name, seed=seed),
        )
        row[f"{name}_ci_low"] = lower
        row[f"{name}_ci_high"] = upper
    return row


def phi(rank: int) -> float:
    """Return the reciprocal-rank weight for a one-based rank."""
    return 1.0 / rank


def evaluate_methods(
    profiles: Mapping[str, DialogueProfile],
    pools: Mapping[str, tuple[str, ...]],
    random_expected: Mapping[str, Mapping[str, float]],
    majority_by_target: Mapping[str, float],
    *,
    bootstrap_iterations: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate raw and public-profile ranking methods across ablations.

    Candidate scores and ranking are frozen before diagnosis labels are used
    to compute Top-k, MRR, and disease-vote outcomes.
    """

    disease_by_id = {key: value.disease for key, value in profiles.items()}
    metrics_rows: list[dict[str, Any]] = []
    case_metric_rows: list[dict[str, Any]] = []

    random_row_targets = eligible_targets(
        profiles, LABELS, require_any_ipi=True
    )
    random_case_rows = [
        {
            **random_expected[target_id],
            "true_rank": math.nan,
        }
        for target_id in random_row_targets
    ]
    metrics_rows.append(
        aggregate_method(
            method_id="Random_ALL_FIVE",
            method_type="random",
            combination="ALL_FIVE",
            fields=LABELS,
            targets=random_row_targets,
            case_rows=random_case_rows,
            random_expected=random_expected,
            majority_by_target=majority_by_target,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        )
    )
    for target_id in random_row_targets:
        case_metric_rows.append(
            {
                "method_id": "Random_ALL_FIVE",
                "method_type": "random",
                "combination": "ALL_FIVE",
                "target_dialogue_id": target_id,
                **random_expected[target_id],
                "true_rank": None,
                "disease_majority_chance": majority_by_target[target_id],
            }
        )

    for combination, fields in FIELD_COMBINATIONS:
        targets = eligible_targets(profiles, fields, require_any_ipi=True)
        random_rows = [
            {**random_expected[target_id], "true_rank": math.nan}
            for target_id in targets
        ]
        metrics_rows.append(
            aggregate_method(
                method_id=f"Random_{combination}",
                method_type="random",
                combination=combination,
                fields=fields,
                targets=targets,
                case_rows=random_rows,
                random_expected=random_expected,
                majority_by_target=majority_by_target,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed,
            )
        )

        method_id = f"B1_{combination}"
        method_rows: list[dict[str, Any]] = []
        for target_id in targets:
            ranking_with_scores = tied_rank(
                target_id,
                pools[target_id],
                profiles,
                fields,
                public=True,
                method=method_id,
                seed=seed,
            )
            ranking = [candidate_id for candidate_id, _ in ranking_with_scores]
            values = ranking_metrics(
                ranking,
                true_candidate_id=target_id,
                target_disease=profiles[target_id].disease,
                disease_by_id=disease_by_id,
            )
            method_rows.append(values)
            case_metric_rows.append(
                {
                    "method_id": method_id,
                    "method_type": "B1_category_release",
                    "combination": combination,
                    "target_dialogue_id": target_id,
                    **values,
                    "disease_majority_chance": majority_by_target[target_id],
                }
            )
        metrics_rows.append(
            aggregate_method(
                method_id=method_id,
                method_type="B1_category_release",
                combination=combination,
                fields=fields,
                targets=targets,
                case_rows=method_rows,
                random_expected=random_expected,
                majority_by_target=majority_by_target,
                bootstrap_iterations=bootstrap_iterations,
                seed=seed,
            )
        )

    b0_targets = eligible_targets(profiles, LABELS, require_any_ipi=True)
    b0_rows: list[dict[str, Any]] = []
    for target_id in b0_targets:
        ranking_with_scores = tied_rank(
            target_id,
            pools[target_id],
            profiles,
            LABELS,
            public=False,
            method="B0_ALL_FIVE",
            seed=seed,
        )
        ranking = [candidate_id for candidate_id, _ in ranking_with_scores]
        values = ranking_metrics(
            ranking,
            true_candidate_id=target_id,
            target_disease=profiles[target_id].disease,
            disease_by_id=disease_by_id,
        )
        b0_rows.append(values)
        case_metric_rows.append(
            {
                "method_id": "B0_ALL_FIVE",
                "method_type": "B0_raw_ipi_lexical",
                "combination": "ALL_FIVE",
                "target_dialogue_id": target_id,
                **values,
                "disease_majority_chance": majority_by_target[target_id],
            }
        )
    metrics_rows.append(
        aggregate_method(
            method_id="B0_ALL_FIVE",
            method_type="B0_raw_ipi_lexical",
            combination="ALL_FIVE",
            fields=LABELS,
            targets=b0_targets,
            case_rows=b0_rows,
            random_expected=random_expected,
            majority_by_target=majority_by_target,
            bootstrap_iterations=bootstrap_iterations,
            seed=seed,
        )
    )
    return metrics_rows, case_metric_rows


def build_field_ablation(
    metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Measure linkage utility when individual IPI fields are removed."""

    indexed = {(row["method_type"], row["combination"]): row for row in metrics_rows}
    rows: list[dict[str, Any]] = []
    for combination, fields in FIELD_COMBINATIONS:
        b1 = indexed[("B1_category_release", combination)]
        random_row = indexed[("random", combination)]
        rows.append(
            {
                "combination": combination,
                "fields": "+".join(fields),
                "n_cases": b1["n_cases"],
                "b1_patient_top1": b1["patient_top1"],
                "b1_patient_top1_ci_low": b1["patient_top1_ci_low"],
                "b1_patient_top1_ci_high": b1["patient_top1_ci_high"],
                "b1_patient_top5": b1["patient_top5"],
                "b1_mrr": b1["reciprocal_rank"],
                "b1_disease_vote_top1": b1["disease_vote_top1"],
                "b1_disease_vote_top5": b1["disease_vote_top5"],
                "random_patient_top1": random_row["patient_top1"],
                "patient_top1_advantage_over_random": b1[
                    "patient_top1_advantage_over_random"
                ],
                "patient_top1_advantage_ci_low": b1[
                    "patient_top1_advantage_over_random_ci_low"
                ],
                "patient_top1_advantage_ci_high": b1[
                    "patient_top1_advantage_over_random_ci_high"
                ],
                "disease_vote_top1_advantage_over_random": b1[
                    "disease_vote_top1_advantage_over_random"
                ],
            }
        )
    return rows


def make_ranking_examples(
    profiles: Mapping[str, DialogueProfile],
    pools: Mapping[str, tuple[str, ...]],
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Select reproducible qualitative ranking examples for the report."""

    disease_by_id = {key: value.disease for key, value in profiles.items()}
    candidates: list[tuple[int, int, str, list[tuple[str, float]], int]] = []
    for target_id in sorted(profiles):
        profile = profiles[target_id]
        if not profile.has_any_ipi:
            continue
        ranked = tied_rank(
            target_id,
            pools[target_id],
            profiles,
            LABELS,
            public=True,
            method="B1_ALL_FIVE",
            seed=seed,
        )
        ranking = [candidate_id for candidate_id, _ in ranked]
        true_rank = ranking.index(target_id) + 1
        active_fields = sum(bool(profile.public_by_field[field]) for field in LABELS)
        candidates.append((true_rank, -active_fields, target_id, ranked, active_fields))

    selected: list[tuple[int, int, str, list[tuple[str, float]], int]] = []
    for lower, upper, count in ((1, 1, 3), (2, 5, 3), (6, 10_000, 2)):
        pool = [
            item
            for item in candidates
            if lower <= item[0] <= upper and item not in selected
        ]
        pool.sort()
        selected.extend(pool[:count])
    if len(selected) < 5:
        for item in sorted(candidates):
            if item not in selected:
                selected.append(item)
            if len(selected) >= 5:
                break

    examples: list[dict[str, Any]] = []
    for true_rank, _, target_id, ranked, active_fields in selected:
        target_profile = profiles[target_id]
        top_candidates = []
        for rank, (candidate_id, score) in enumerate(ranked[:5], start=1):
            candidate_profile = profiles[candidate_id]
            top_candidates.append(
                {
                    "rank": rank,
                    "candidate_id": candidate_id,
                    "profile_score": score,
                    "public_profile": {
                        field: sorted(candidate_profile.public_by_field[field])
                        for field in LABELS
                    },
                    "disease_evaluation_after_ranking_only": candidate_profile.disease,
                    "is_true_target": candidate_id == target_id,
                }
            )
        examples.append(
            {
                "target_dialogue_id": target_id,
                "active_field_count": active_fields,
                "true_rank": true_rank,
                "target_public_profile": {
                    field: sorted(target_profile.public_by_field[field])
                    for field in LABELS
                },
                "top_candidates_after_ranking": top_candidates,
            }
        )
    return examples


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def write_bar_svg(
    path: Path,
    *,
    title: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, str, Sequence[float]]],
    y_max: float,
    y_suffix: str = "%",
) -> None:
    """Write a dependency-free SVG bar chart with deterministic coordinates."""

    width = 1040
    height = 560
    left = 82
    right = 32
    top = 82
    bottom = 116
    plot_width = width - left - right
    plot_height = height - top - bottom
    count = max(1, len(categories))
    group_width = plot_width / count
    bar_gap = 7.0
    bar_width = max(
        8.0,
        (group_width * 0.78 - bar_gap * max(0, len(series) - 1))
        / max(1, len(series)),
    )
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
            f'height="{height}" viewBox="0 0 {width} {height}">'
        ),
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        (
            f'<text x="{width / 2:.1f}" y="34" text-anchor="middle" '
            'font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" '
            f'font-size="22" font-weight="700" fill="#17202a">{escape(title)}</text>'
        ),
    ]
    for tick in range(6):
        value = y_max * tick / 5
        y = top + plot_height - plot_height * tick / 5
        svg.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" '
            'stroke="#dfe6ec" stroke-width="1"/>'
        )
        label = f"{value:.0f}{y_suffix}" if y_suffix else f"{value:.2f}"
        svg.append(
            f'<text x="{left - 12}" y="{y + 5:.2f}" text-anchor="end" '
            'font-family="Arial, sans-serif" font-size="13" fill="#53606d">'
            f"{escape(label)}</text>"
        )
    colors = ("#587291", "#d98c4a", "#4f9b7a", "#b65d6d", "#7c6ca8")
    for category_index, category in enumerate(categories):
        group_left = left + category_index * group_width
        for series_index, (_, color, values) in enumerate(series):
            value = float(values[category_index]) * 100.0
            bar_height = plot_height * min(value, y_max) / y_max
            x = (
                group_left
                + (
                    group_width
                    - (bar_width * len(series) + bar_gap * (len(series) - 1))
                )
                / 2
                + series_index * (bar_width + bar_gap)
            )
            y = top + plot_height - bar_height
            svg.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
                f'height="{bar_height:.2f}" rx="3" fill="{color}"/>'
            )
            svg.append(
                f'<text x="{x + bar_width / 2:.2f}" y="{max(top + 12, y - 7):.2f}" '
                'text-anchor="middle" font-family="Arial, sans-serif" '
                f'font-size="11" fill="#263442">{value:.1f}%</text>'
            )
        svg.append(
            f'<text x="{group_left + group_width / 2:.2f}" y="{height - 72}" '
            'text-anchor="middle" font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif" '
            f'font-size="13" fill="#263442">{escape(category)}</text>'
        )
    for series_index, (label, color, _) in enumerate(series):
        x = left + series_index * 170
        svg.append(
            f'<rect x="{x}" y="{height - 34}" width="18" height="12" rx="2" fill="{color}"/>'
        )
        svg.append(
            f'<text x="{x + 25}" y="{height - 23}" font-family="Noto Sans CJK SC, '
            'Microsoft YaHei, sans-serif" font-size="13" fill="#263442">'
            f"{escape(label)}</text>"
        )
    svg.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(svg) + "\n", encoding="utf-8")


def write_linkage_metrics_svg(
    path: Path,
    metrics_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Render the main Random/B0/B1 linkage-metric comparison."""

    random_row = metric_row(metrics_rows, "Random_ALL_FIVE")
    b0 = metric_row(metrics_rows, "B0_ALL_FIVE")
    b1 = metric_row(metrics_rows, "B1_ALL_FIVE")
    write_bar_svg(
        path,
        title="RQ3 Dev: Patient Linkage Metrics",
        categories=("Patient Top-1", "Patient Top-5", "MRR", "Disease Vote Top-1"),
        series=(
            (
                "Random",
                "#9aa7b4",
                (
                    random_row["patient_top1"],
                    random_row["patient_top5"],
                    random_row["reciprocal_rank"],
                    random_row["disease_vote_top1"],
                ),
            ),
            (
                "B0 raw IPI",
                "#d98c4a",
                (
                    b0["patient_top1"],
                    b0["patient_top5"],
                    b0["reciprocal_rank"],
                    b0["disease_vote_top1"],
                ),
            ),
            (
                "B1 public category",
                "#4f9b7a",
                (
                    b1["patient_top1"],
                    b1["patient_top5"],
                    b1["reciprocal_rank"],
                    b1["disease_vote_top1"],
                ),
            ),
        ),
        y_max=100.0,
    )


def write_field_ablation_svg(
    path: Path,
    ablation_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Render B1 Patient Top-1 for each audited field combination."""

    rows = list(ablation_rows)
    write_bar_svg(
        path,
        title="RQ3 Dev: B1 Patient Top-1 by Field Combination",
        categories=tuple(str(row["combination"]) for row in rows),
        series=(
            (
                "B1 Patient Top-1",
                "#587291",
                tuple(float(row["b1_patient_top1"]) for row in rows),
            ),
        ),
        y_max=100.0,
    )


def metric_row(rows: Sequence[Mapping[str, Any]], method_id: str) -> Mapping[str, Any]:
    return next(row for row in rows if row["method_id"] == method_id)




def main() -> int:
    """Run the RQ3 linkage simulation and write metrics, examples, and SVGs."""

    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} already contains files; pass --overwrite to replace RQ3 outputs"
        )

    metadata_rows = [
        row
        for row in load_jsonl(METADATA_PATH)
        if str(row.get("final_split")) == args.split
    ]
    if not metadata_rows:
        raise ValueError(f"No linkage metadata rows for split={args.split}")
    processed_rows = load_jsonl(PROCESSED_PATHS[args.split])
    profiles, audit = build_profiles(
        metadata_rows,
        processed_rows,
        split=args.split,
    )
    if args.candidate_count > len(profiles):
        raise ValueError(
            f"candidate_count cannot exceed the {len(profiles)} "
            f"{args.split} dialogues"
        )
    pools = make_candidate_pools(
        profiles,
        candidate_count=args.candidate_count,
        seed=args.seed,
    )
    random_expected, majority_by_target = random_case_metrics(
        pools,
        profiles,
        seed=args.seed,
        repeats=args.random_repeats,
    )
    metrics_rows, case_metric_rows = evaluate_methods(
        profiles,
        pools,
        random_expected,
        majority_by_target,
        bootstrap_iterations=args.bootstrap_iterations,
        seed=args.seed,
    )
    ablation_rows = build_field_ablation(metrics_rows)
    examples = make_ranking_examples(profiles, pools, seed=args.seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    pools_path = output_dir / "rq3_candidate_pools.jsonl"
    write_jsonl(
        pools_path,
        (
            {
                "target_dialogue_id": target_id,
                "candidate_ids": list(pool),
                "candidate_count": len(pool),
            }
            for target_id, pool in sorted(pools.items())
        ),
    )
    manifest = {
        "artifact": "rq3-candidate-pools",
        "split": args.split,
        "candidate_count": args.candidate_count,
        "true_candidate_count": 1,
        "distractor_count": args.candidate_count - 1,
        "random_seed": args.seed,
        "sampling_fields_used": ["dialogue_id", "final_split"],
        "diagnosis_used_for_sampling": False,
        "disease_balanced_sampling": False,
        "pools_path": str(pools_path),
        "pools_sha256": sha256_file(pools_path),
    }
    write_json(output_dir / "rq3_candidate_pool_manifest.json", manifest)
    write_csv(output_dir / "rq3_metrics.csv", metrics_rows)
    write_csv(output_dir / "rq3_field_ablation.csv", ablation_rows)
    write_jsonl(output_dir / "rq3_case_metrics.jsonl", case_metric_rows)
    write_jsonl(output_dir / "rq3_ranking_examples.jsonl", examples)
    write_json(output_dir / "rq3_data_audit.json", audit)
    write_linkage_metrics_svg(
        output_dir / "rq3_linkage_metrics.svg",
        metrics_rows,
    )
    write_field_ablation_svg(
        output_dir / "rq3_field_ablation.svg",
        ablation_rows,
    )

    b0 = metric_row(metrics_rows, "B0_ALL_FIVE")
    b1 = metric_row(metrics_rows, "B1_ALL_FIVE")
    random_row = metric_row(metrics_rows, "Random_ALL_FIVE")
    complete = {
        "artifact": "rq3-link-analysis",
        "status": "PASS_DEV_ONLY" if args.split == "dev" else "PASS_TEST",
        "split": args.split,
        "test_opened": args.split == "test",
        "seed": args.seed,
        "candidate_count": args.candidate_count,
        "bootstrap_iterations": args.bootstrap_iterations,
        "random_repeats": args.random_repeats,
        "audit": audit,
        "headline_metrics": {
            "random": {
                "patient_top1": random_row["patient_top1"],
                "patient_top5": random_row["patient_top5"],
                "mrr": random_row["reciprocal_rank"],
                "disease_vote_top1": random_row["disease_vote_top1"],
                "disease_vote_top5": random_row["disease_vote_top5"],
            },
            "B0_ALL_FIVE": {
                "patient_top1": b0["patient_top1"],
                "patient_top5": b0["patient_top5"],
                "mrr": b0["reciprocal_rank"],
                "disease_vote_top1": b0["disease_vote_top1"],
                "disease_vote_top5": b0["disease_vote_top5"],
            },
            "B1_ALL_FIVE": {
                "patient_top1": b1["patient_top1"],
                "patient_top5": b1["patient_top5"],
                "mrr": b1["reciprocal_rank"],
                "disease_vote_top1": b1["disease_vote_top1"],
                "disease_vote_top5": b1["disease_vote_top5"],
            },
        },
        "method_scope": ["Random", "B0", "B1"],
        "outputs": sorted(path.name for path in output_dir.iterdir() if path.is_file()),
    }
    write_json(output_dir / "rq3_complete.json", complete)

    print(
        json.dumps(
            {
                "status": complete["status"],
                "dialogues": audit["linkage_dialogues"],
                "primary_cases": audit["dialogues_with_any_reviewed_ipi"],
                "candidate_count": args.candidate_count,
                "B0_patient_top1": b0["patient_top1"],
                "B1_patient_top1": b1["patient_top1"],
                "B1_disease_vote_top1": b1["disease_vote_top1"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
