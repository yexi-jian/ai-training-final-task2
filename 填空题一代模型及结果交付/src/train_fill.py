"""Fine-tune the mT5 fill-blank baseline and select a checkpoint on dev."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.optimization import Adafactor

from common import PROCESSED, PREDICTIONS, RESULTS, CONFIGS, LOGS, parse_model_output, generation_limit, write_json, write_jsonl
from scoring import bleu1_scores, score_fill_prediction


class FillDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        max_input_len: int,
        max_target_len: int,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.rows[index]
        source = self.tokenizer(
            row["prompt"],
            max_length=self.max_input_len,
            truncation=True,
            add_special_tokens=True,
        )
        target = self.tokenizer(
            row["target"],
            max_length=self.max_target_len,
            truncation=True,
            add_special_tokens=True,
        )
        return {
            "input_ids": source["input_ids"],
            "attention_mask": source["attention_mask"],
            "labels": target["input_ids"],
        }


def collate_batch(batch: list[dict[str, list[int]]], pad_token_id: int) -> dict[str, torch.Tensor]:
    max_input = max(len(item["input_ids"]) for item in batch)
    max_label = max(len(item["labels"]) for item in batch)
    input_ids = torch.full((len(batch), max_input), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full((len(batch), max_label), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        src_len = len(item["input_ids"])
        tgt_len = len(item["labels"])
        input_ids[i, :src_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask[i, :src_len] = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels[i, :tgt_len] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def tokenize_validation(rows: list[dict[str, Any]], tokenizer: Any, max_input_len: int) -> list[dict[str, Any]]:
    for row in rows:
        encoded = tokenizer(
            row["prompt"],
            max_length=max_input_len,
            truncation=True,
            add_special_tokens=True,
        )
        row["_input_ids"] = encoded["input_ids"]
        row["_attention_mask"] = encoded["attention_mask"]
    return rows


def evaluate(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: torch.device,
    max_input_len: int,
    eval_batch_size: int,
    num_beams: int,
    max_new_tokens: int | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    typed_rows = tokenize_validation(rows, tokenizer, max_input_len)
    predictions_by_id: dict[str, dict[str, Any]] = {}
    padded_rows: list[dict[str, Any]] = []
    for start in range(0, len(typed_rows), eval_batch_size):
        chunk = typed_rows[start : start + eval_batch_size]
        max_len = max(len(row["_input_ids"]) for row in chunk)
        pad_id = tokenizer.pad_token_id
        input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros_like(input_ids)
        for i, row in enumerate(chunk):
            ids = row["_input_ids"]
            input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            attention_mask[i, : len(ids)] = torch.tensor(row["_attention_mask"], dtype=torch.long, device=device)
        limit = max_new_tokens
        if limit is None:
            limit = generation_limit(max(int(row.get("blank_count") or 1) for row in chunk))
        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=limit,
                num_beams=num_beams,
                early_stopping=True,
            )
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for row, text in zip(chunk, texts):
            prediction, err = parse_model_output(text)
            if prediction is None:
                loss_reason = err or "parse_error"
                score = None
            elif len(prediction) != int(row["blank_count"]):
                loss_reason = "invalid_format"
                score = None
            else:
                score, loss_reason, _ = score_fill_prediction(
                    prediction,
                    row["accepted_per_blank"],
                    row.get("subject"),
                )
            record = {
                "id": row["id"],
                "question_type": row["question_type"],
                "subject": row.get("subject"),
                "school_stage": row.get("school_stage"),
                "blank_count": row["blank_count"],
                "prediction": prediction,
                "raw_generation": text,
                "score": score,
                "loss_reason": loss_reason,
            }
            predictions_by_id[row["id"]] = record
            padded_rows.append(record)

    correct = sum(1 for rec in predictions_by_id.values() if rec["score"] == 1)
    valid = sum(1 for rec in predictions_by_id.values() if rec["score"] is not None)
    expected = len(rows)
    bleu = bleu1_scores(rows, predictions_by_id)
    metrics = {
        "expected": expected,
        "valid": valid,
        "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / expected, 6) if expected else None,
        "coverage": round(valid / expected, 6) if expected else 0.0,
        "bleu1": bleu,
    }
    return metrics, padded_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--train-file", type=str, default=str(PROCESSED / "fill_train.jsonl"))
    parser.add_argument("--dev-file", type=str, default=str(PROCESSED / "fill_dev.jsonl"))
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-input-len", type=int, default=512)
    parser.add_argument("--max-target-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=("adafactor", "adamw"), default="adafactor")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-file", type=str, default=str(LOGS / "fill_train_log.jsonl"))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_rows = [json.loads(line) for line in Path(args.train_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_rows = [json.loads(line) for line in Path(args.dev_file).read_text(encoding="utf-8").splitlines() if line.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True)
    if args.dropout is not None:
        model.config.dropout_rate = args.dropout
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)

    train_dataset = FillDataset(train_rows, tokenizer, args.max_input_len, args.max_target_len)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=lambda batch: collate_batch(batch, tokenizer.pad_token_id),
    )
    if args.optimizer == "adafactor":
        optimizer = Adafactor(
            model.parameters(),
            lr=args.lr,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=args.weight_decay,
            scale_parameter=False,
            relative_step=False,
            warmup_init=False,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    use_bf16 = False
    if device.type == "cuda":
        try:
            use_bf16 = torch.cuda.is_bf16_supported()
        except Exception:
            use_bf16 = False
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not use_bf16)

    best_em = -1.0
    best_bleu = -1.0
    best_epoch = 0
    bad_epochs = 0
    epoch_history: list[dict[str, Any]] = []
    start_time = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        epoch_batches = 0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss / args.grad_accum
            if use_bf16:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            epoch_loss += float(loss.detach().item()) * args.grad_accum
            epoch_batches += 1
            if step % args.grad_accum == 0 or step == len(loader):
                if use_bf16:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                else:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                scheduler.step()
                optimizer.zero_grad()

        train_loss = epoch_loss / max(1, epoch_batches)
        metrics, dev_predictions = evaluate(
            model,
            tokenizer,
            [dict(row) for row in dev_rows],
            device,
            args.max_input_len,
            args.eval_batch_size,
            args.num_beams,
            args.max_new_tokens,
        )
        em = metrics["accuracy_expected"] if metrics["accuracy_expected"] is not None else -1.0
        bleu = metrics["bleu1"]["macro"] if metrics["bleu1"]["macro"] is not None else -1.0
        event = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "dev_accuracy_valid": metrics["accuracy_valid"],
            "dev_accuracy_expected": metrics["accuracy_expected"],
            "dev_bleu1": metrics["bleu1"],
            "seconds": round(time.time() - start_time, 2),
        }
        epoch_history.append(event)
        log_path.open("a", encoding="utf-8").write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)

        improved = (em > best_em) or (em == best_em and bleu > best_bleu)
        if improved:
            best_em = em
            best_bleu = bleu
            best_epoch = epoch
            bad_epochs = 0
            model.save_pretrained(output_dir, safe_serialization=False)
            tokenizer.save_pretrained(output_dir)
            write_jsonl(RESULTS / "fill_dev_predictions_best.jsonl", dev_predictions)
            write_json(RESULTS / "fill_dev_metrics_best.json", {"epoch": epoch, **metrics})
        else:
            bad_epochs += 1
            if bad_epochs >= args.early_stop_patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break
        model.train()

    # Freeze and record the selected checkpoint and its dev predictions.
    final_metrics = {}
    if (output_dir / "config.json").exists():
        tokenizer2 = AutoTokenizer.from_pretrained(output_dir, local_files_only=True)
        model2 = AutoModelForSeq2SeqLM.from_pretrained(output_dir, local_files_only=True)
        model2.to(device)
        final_metrics, final_predictions = evaluate(
            model2,
            tokenizer2,
            [dict(row) for row in dev_rows],
            device,
            args.max_input_len,
            args.eval_batch_size,
            args.num_beams,
            args.max_new_tokens,
        )
        write_jsonl(RESULTS / "fill_dev_predictions.jsonl", final_predictions)
        write_json(RESULTS / "fill_dev_metrics.json", {"epoch": best_epoch, **final_metrics})

    config = {
        "model_id": "mt5-base-zh-fill",
        "model_version": "v1",
        "run_id": "run01",
        "base_model": str(Path(args.model_dir).resolve()),
        "model_dir": str(output_dir.resolve()),
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_dev_accuracy_expected": best_em,
        "best_dev_bleu1_macro": best_bleu,
        "epoch_history": epoch_history,
        "final_dev_metrics": final_metrics,
        "device": str(device),
    }
    write_json(output_dir / "training_config.json", config)
    write_json(CONFIGS / "fill_baseline.json", config)
    print("done", json.dumps({"best_epoch": best_epoch, "dev": final_metrics}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
