"""Train one transformer token-classification model for RQ1-A."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from rq1_common import (
    ID2LABEL,
    LABEL2ID,
    char_label_counts,
    decode_probabilities_to_spans,
    evaluate_bundle,
    evaluate_overall,
    filter_predictions,
    json_write,
    jsonl_write,
    load_split,
    per_class_rows,
    prediction_partition_rows,
    reference_span_dicts,
    span_label_counts,
    summary_row,
)


class EncodedDataset(Dataset):
    """Serve pre-tokenized WordPiece records without silent truncation."""

    def __init__(self, records: list[dict[str, Any]], tokenizer, max_length: int):
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Validate alignment and return one model-ready token sequence."""
        record = self.records[index]
        if bool(record.get("over_512")):
            raise ValueError(
                f"record {record['id']} exceeds the model input limit; "
                "silent truncation is forbidden"
            )
        if len(record["input_tokens"]) > self.max_length:
            raise ValueError(
                f"record {record['id']} has {len(record['input_tokens'])} tokens, "
                f"above --max-length={self.max_length}"
            )
        if not (
            len(record["input_tokens"])
            == len(record["bio_label_ids"])
            == len(record["input_token_offsets"])
        ):
            raise ValueError(f"record {record['id']} has misaligned model fields")
        input_ids = self.tokenizer.convert_tokens_to_ids(
            list(record["input_tokens"][: self.max_length])
        )
        labels = list(record["bio_label_ids"][: self.max_length])
        offsets = [tuple(pair) for pair in record["input_token_offsets"][: self.max_length]]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "offsets": offsets,
        }


class PadCollator:
    """Pad token batches while retaining per-record character offsets."""

    def __init__(self, pad_token_id: int, *, use_token_type_ids: bool):
        self.pad_token_id = pad_token_id
        self.use_token_type_ids = use_token_type_ids

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Build padded tensors and keep offsets in Python lists."""
        max_length = max(len(row["input_ids"]) for row in rows)
        batch_size = len(rows)
        input_ids = torch.full(
            (batch_size, max_length), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
        labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
        token_type_ids = torch.zeros((batch_size, max_length), dtype=torch.long)
        offsets: list[list[tuple[int, int]]] = []
        for row_index, row in enumerate(rows):
            length = len(row["input_ids"])
            input_ids[row_index, :length] = torch.tensor(row["input_ids"])
            attention_mask[row_index, :length] = torch.tensor(row["attention_mask"])
            labels[row_index, :length] = torch.tensor(row["labels"])
            offsets.append(list(row["offsets"]))
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "offsets": offsets,
        }
        if self.use_token_type_ids:
            batch["token_type_ids"] = token_type_ids
        return batch


def build_parser() -> argparse.ArgumentParser:
    """Define the reproducible training and evaluation settings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--training-mode",
        choices=("full_finetune", "frozen_encoder", "random_label_control"),
        default="full_finetune",
    )
    parser.add_argument(
        "--class-weight-mode",
        choices=("none", "sqrt_inverse", "balanced"),
        default="sqrt_inverse",
    )
    parser.add_argument(
        "--sampler-mode",
        choices=("natural", "positive_balanced"),
        default="positive_balanced",
    )
    parser.add_argument(
        "--max-train-records",
        type=int,
        default=0,
        help="Optional smoke-test limit; 0 uses the complete training split.",
    )
    parser.add_argument(
        "--max-dev-records",
        type=int,
        default=0,
        help="Optional smoke-test limit; 0 uses the complete dev split.",
    )
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-model", action="store_true")
    return parser


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for a repeatable model run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_trainable(model, mode: str) -> dict[str, int | str]:
    """Freeze or unfreeze parameters according to the declared ablation."""
    if mode == "full_finetune":
        pass
    elif mode == "frozen_encoder":
        for parameter in model.parameters():
            parameter.requires_grad = False
        found = False
        for name, parameter in model.named_parameters():
            if name.startswith("classifier."):
                parameter.requires_grad = True
                found = True
        if not found:
            raise RuntimeError("Frozen encoder mode found no classifier parameters")
    elif mode == "random_label_control":
        pass
    else:
        raise ValueError(mode)
    trainable = [p for p in model.parameters() if p.requires_grad]
    return {
        "training_mode": mode,
        "trainable_parameter_count": sum(p.numel() for p in trainable),
        "total_parameter_count": sum(p.numel() for p in model.parameters()),
    }


def class_weights(mode: str, records: Sequence[dict[str, Any]], device: str) -> torch.Tensor:
    """Build loss weights from the training split only."""
    counts = {label: 0 for label in LABEL2ID}
    for record in records:
        for label_id in record["bio_label_ids"]:
            label_id = int(label_id)
            if label_id in ID2LABEL:
                counts[ID2LABEL[label_id]] += 1
    weights = torch.ones(len(LABEL2ID), dtype=torch.float32, device=device)
    if mode == "none":
        return weights
    positive = torch.tensor(
        [max(counts[label], 1) for label in LABEL2ID], dtype=torch.float32
    )
    if mode == "balanced":
        raw = positive.sum() / (len(LABEL2ID) * positive)
    elif mode == "sqrt_inverse":
        raw = torch.rsqrt(positive)
        raw = raw / raw.mean()
    else:
        raise ValueError(mode)
    return raw.to(device)


def randomize_training_categories(
    records: Sequence[dict[str, Any]], seed: int
) -> list[dict[str, Any]]:
    raise NotImplementedError(
        "The random-category control is intentionally disabled until labels "
        "are rebuilt from the tokenizer's original text offsets."
    )


def sampler_for_records(
    records: Sequence[dict[str, Any]], mode: str, seed: int
) -> WeightedRandomSampler | None:
    """Create the positive-aware training sampler without altering dev/test."""
    if mode == "natural":
        return None
    positive_flags = [
        bool(record.get("spans"))
        or any(label != "O" for label in record.get("bio_labels", []))
        for record in records
    ]
    positive = sum(positive_flags)
    negative = len(records) - positive
    if positive == 0 or negative == 0:
        return None
    weights = [
        (0.5 / positive) if is_positive else (0.5 / negative)
        for is_positive in positive_flags
    ]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(records),
        replacement=True,
        generator=generator,
    )


def move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def forward_arguments(batch: dict[str, Any]) -> dict[str, Any]:
    inputs = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
    }
    if "token_type_ids" in batch:
        inputs["token_type_ids"] = batch["token_type_ids"]
    return inputs


def collect_predictions(
    model,
    loader: DataLoader,
    records: Sequence[dict[str, Any]],
    device: str,
) -> dict[str, list[dict[str, Any]]]:
    """Collect legal BIO spans in original character coordinates."""
    model.eval()
    predictions: dict[str, list[dict[str, Any]]] = {}
    processed = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            outputs = model(**forward_arguments(batch))
            probabilities = torch.softmax(outputs.logits, dim=-1)
            batch_records = records[processed : processed + len(batch["input_ids"])]
            for row, record in enumerate(batch_records):
                attention = batch["attention_mask"][row]
                length = int(attention.sum().item())
                spans = decode_probabilities_to_spans(
                    probabilities[row, :length].float().cpu().tolist(),
                    batch["offsets"][row][:length],
                    text=str(record["text"]),
                )
                predictions[str(record["id"])] = spans
            processed += len(batch_records)
    if len(predictions) != len(records):
        raise RuntimeError(
            f"Predicted {len(predictions)} records, expected {len(records)}"
        )
    return predictions


def threshold_search(
    records: Sequence[dict[str, Any]],
    raw_predictions: dict[str, list[dict[str, Any]]],
    thresholds: Sequence[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate candidate confidence thresholds on the dev split."""
    best_threshold = 0.0
    best_score = -1.0
    best_metrics: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        filtered = filter_predictions(raw_predictions, threshold)
        overall = evaluate_overall(records, filtered)
        strict = overall["strict_typed"]
        score = 0.7 * float(strict["f1"]) + 0.3 * float(strict["macro_f1"])
        boundary_f1 = float(overall["boundary_only"]["f1"])
        rows.append(
            {
                "threshold": threshold,
                "strict_f1": float(strict["f1"]),
                "macro_f1": float(strict["macro_f1"]),
                "boundary_f1": boundary_f1,
                "selection_score": score,
            }
        )
        if score > best_score:
            best_score = score
            best_threshold = threshold
            best_metrics = {
                "strict_f1": float(strict["f1"]),
                "macro_f1": float(strict["macro_f1"]),
                "boundary_f1": boundary_f1,
            }
    assert best_metrics
    return (
        {
            "threshold": best_threshold,
            "selection_score": best_score,
            **best_metrics,
        },
        rows,
    )


def main() -> None:
    """Train one transformer model and write dev-only selection artifacts."""
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    # Transformer forward passes require WordPiece-level records. The frozen
    # evaluator, however, is character-level and must only receive char_bio
    # records; passing WordPiece BIO here silently corrupts gold span offsets.
    train_model_records = load_split("train", tokenized=True)
    train_eval_records = load_split("train", tokenized=False)
    dev_model_records = load_split("dev", tokenized=True)
    dev_eval_records = load_split("dev", tokenized=False)
    if args.max_train_records > 0:
        train_model_records = train_model_records[: args.max_train_records]
        train_eval_records = train_eval_records[: args.max_train_records]
    if args.max_dev_records > 0:
        dev_model_records = dev_model_records[: args.max_dev_records]
        dev_eval_records = dev_eval_records[: args.max_dev_records]
    if [record["id"] for record in train_model_records] != [
        record["id"] for record in train_eval_records
    ]:
        raise RuntimeError("Tokenized and character-level train records are misaligned")
    if [record["id"] for record in dev_model_records] != [
        record["id"] for record in dev_eval_records
    ]:
        raise RuntimeError("Tokenized and character-level dev records are misaligned")
    if args.training_mode == "random_label_control":
        train_model_records = randomize_training_categories(
            train_model_records, args.seed
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.unk_token
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_path,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    model.to(device)
    use_token_type_ids = (
        "token_type_ids" in inspect.signature(model.forward).parameters
    )
    training_configuration = configure_trainable(model, args.training_mode)

    collator = PadCollator(
        int(tokenizer.pad_token_id), use_token_type_ids=use_token_type_ids
    )
    train_dataset = EncodedDataset(
        train_model_records, tokenizer, args.max_length
    )
    dev_dataset = EncodedDataset(dev_model_records, tokenizer, args.max_length)
    sampler = sampler_for_records(
        train_model_records, args.sampler_mode, args.seed
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        collate_fn=collator,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=round(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    weights = class_weights(
        args.class_weight_mode,
        train_model_records,
        device,
    )
    use_bf16 = device == "cuda"
    thresholds = tuple(round(value / 10, 1) for value in range(10))
    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_epoch = -1
    best_threshold = 0.0
    best_bundle: dict[str, Any] | None = None
    best_raw_predictions: dict[str, list[dict[str, Any]]] | None = None
    stale = 0
    started = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                outputs = model(**forward_arguments(batch))
                loss = torch.nn.functional.cross_entropy(
                    outputs.logits.view(-1, len(LABEL2ID)),
                    batch["labels"].view(-1),
                    weight=weights,
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            if args.log_every and step % args.log_every == 0:
                print(
                    f"{args.model_id} epoch={epoch} step={step}/{len(train_loader)} "
                    f"loss={running_loss / step:.5f}",
                    flush=True,
                )
        raw_predictions = collect_predictions(
            model, dev_loader, dev_model_records, device
        )
        selected, threshold_rows = threshold_search(
            dev_eval_records, raw_predictions, thresholds
        )
        entry = {
            "epoch": epoch,
            "train_loss": running_loss / max(len(train_loader), 1),
            "epoch_seconds": time.perf_counter() - epoch_started,
            "selected": selected,
            "threshold_search": threshold_rows,
        }
        history.append(entry)
        print(
            json.dumps(
                {
                    "model_id": args.model_id,
                    "epoch": epoch,
                    "train_loss": entry["train_loss"],
                    "threshold": selected["threshold"],
                    "strict_f1": selected["strict_f1"],
                    "macro_f1": selected["macro_f1"],
                    "boundary_f1": selected["boundary_f1"],
                    "score": selected["selection_score"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if selected["selection_score"] > best_score:
            best_score = selected["selection_score"]
            best_epoch = epoch
            best_threshold = float(selected["threshold"])
            best_raw_predictions = raw_predictions
            best_bundle = evaluate_bundle(
                dev_eval_records,
                filter_predictions(best_raw_predictions, best_threshold),
            )
            stale = 0
            if args.save_model:
                model.save_pretrained(output_dir)
                tokenizer.save_pretrained(output_dir)
        else:
            stale += 1
        if args.patience > 0 and stale >= args.patience:
            break

    if best_bundle is None:
        raise RuntimeError("No epoch was selected")
    if best_raw_predictions is None:
        raise RuntimeError("Best epoch predictions were not retained")
    best_predictions = filter_predictions(best_raw_predictions, best_threshold)
    result = {
        "status": "completed",
        "stage": "RQ1-A",
        "split": "dev",
        "test_opened": False,
        "model_id": args.model_id,
        "model_path": str(args.model_path),
        "seed": args.seed,
        "device": device,
        "max_length_cap": args.max_length,
        "dynamic_padding": True,
        "training_configuration": training_configuration,
        "class_weight_mode": args.class_weight_mode,
        "sampler_mode": args.sampler_mode,
        "class_weights": {
            ID2LABEL[index]: float(weights[index].item())
            for index in range(len(LABEL2ID))
        },
        "train_records": len(train_model_records),
        "dev_records": len(dev_eval_records),
        "train_span_counts": span_label_counts(train_eval_records),
        "dev_span_counts": span_label_counts(dev_eval_records),
        "train_char_label_counts": char_label_counts(train_eval_records),
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "best_dev_selection_score": best_score,
        "history": history,
        "dev_bundle": best_bundle,
        "dev_summary": summary_row(
            best_bundle,
            model_id=args.model_id,
            task_scope="end_to_end_char_span_detection",
            split="dev",
            threshold=best_threshold,
        ),
        "dev_per_class": per_class_rows(
            best_bundle,
            model_id=args.model_id,
            task_scope="end_to_end_char_span_detection",
            split="dev",
        ),
        "dev_partitions": prediction_partition_rows(
            dev_eval_records,
            best_predictions,
            model_id=args.model_id,
            task_scope="end_to_end_char_span_detection",
            split="dev",
            threshold=best_threshold,
            bundle=best_bundle,
        ),
        "training_seconds": time.perf_counter() - started,
        "peak_cuda_memory_mb": (
            torch.cuda.max_memory_allocated() / (1024**2)
            if device == "cuda"
            else None
        ),
        "label_status": "single_annotator_manually_verified_labels",
        "human_gold": False,
        "scope": (
            "Train on train, select epoch and confidence threshold on dev. "
            "Sealed test is not read."
        ),
    }
    json_write(output_dir / "metrics.json", result)
    jsonl_write(
        output_dir / "dev_predictions.jsonl",
        (
            {
                "id": record["id"],
                "text": record["text"],
                "gold_spans": reference_span_dicts(record),
                "predicted_spans": best_predictions[str(record["id"])],
            }
            for record in dev_eval_records
        ),
    )
    print(
        json.dumps(
            {
                "model_id": args.model_id,
                "status": "completed",
                "best_epoch": best_epoch,
                "best_threshold": best_threshold,
                "strict_f1": best_bundle["overall"]["strict_typed"]["f1"],
                "macro_f1": best_bundle["overall"]["strict_typed"]["macro_f1"],
                "boundary_f1": best_bundle["overall"]["boundary_only"]["f1"],
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

