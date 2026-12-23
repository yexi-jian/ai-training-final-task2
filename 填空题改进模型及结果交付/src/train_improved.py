"""Fine-tune / continue-train an mT5 fill-blank model with configurable recipe.

Parent: baseline src/train_fill.py. The output of each run is self-contained in
--output-dir (best checkpoint, epoch history, dev metrics, dev predictions).
"""

from __future__ import annotations

import argparse
import json
import os
import random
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

from common import PROCESSED, read_jsonl, write_json, write_jsonl
from eval_utils import generate_and_parse
from plain_utils import generate_plain, parse_plain_output
from scoring import bleu1_scores, score_fill_prediction


class FillDataset(Dataset):
    def __init__(self, rows, tokenizer, max_input_len, max_target_len):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        source = self.tokenizer(row["prompt"], max_length=self.max_input_len,
                                truncation=True, add_special_tokens=True)
        target = self.tokenizer(row["target"], max_length=self.max_target_len,
                                truncation=True, add_special_tokens=True)
        return {
            "input_ids": source["input_ids"],
            "attention_mask": source["attention_mask"],
            "labels": target["input_ids"],
        }


def collate_batch(batch, pad_token_id):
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


def evaluate(model, tokenizer, rows, device, max_input_len, eval_batch_size, num_beams, max_new_tokens, parse_mode="json"):
    model.eval()
    if parse_mode == "plain":
        preds = generate_plain(
            model, tokenizer, rows, device,
            max_input_len=max_input_len, batch_size=eval_batch_size,
            num_beams=num_beams, max_new_tokens=max_new_tokens,
        )
    else:
        preds = generate_and_parse(
            model, tokenizer, rows, device,
            max_input_len=max_input_len, batch_size=eval_batch_size,
            num_beams=num_beams, max_new_tokens=max_new_tokens,
        )
    pred_by_id = {}
    for row, (prediction, raw, err) in zip(rows, preds):
        if prediction is None:
            score, reason = None, err or "parse_error"
        else:
            score, reason, _ = score_fill_prediction(prediction, row["accepted_per_blank"], row.get("subject"))
        pred_by_id[row["id"]] = {
            "id": row["id"], "question_type": row["question_type"], "subject": row.get("subject"),
            "school_stage": row.get("school_stage"), "blank_count": row["blank_count"],
            "prediction": prediction, "raw_generation": raw, "score": score, "loss_reason": reason,
        }
    correct = sum(1 for r in pred_by_id.values() if r["score"] == 1)
    valid = sum(1 for r in pred_by_id.values() if r["score"] is not None)
    bleu = bleu1_scores(rows, pred_by_id)
    metrics = {
        "expected": len(rows), "valid": valid, "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / len(rows), 6) if rows else None,
        "coverage": round(valid / len(rows), 6) if rows else 0.0,
        "bleu1": bleu,
    }
    return metrics, [pred_by_id[r["id"]] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model-dir", required=True)
    ap.add_argument("--train-file", type=str, default=str(PROCESSED / "fill_train.jsonl"))
    ap.add_argument("--dev-file", type=str, default=str(PROCESSED / "fill_dev.jsonl"))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-input-len", type=int, default=512)
    ap.add_argument("--max-target-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--optimizer", choices=("adafactor", "adamw"), default="adafactor")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--early-stop-patience", type=int, default=3)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--save-every-epoch", action="store_true",
                    help="also save per-epoch checkpoints under output_dir/epoch_{e}")
    ap.add_argument("--save-from-epoch", type=int, default=1)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--log-file", type=str, default=None)
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--parse-mode", choices=("json", "plain"), default="json",
                    help="how to parse model output during dev evaluation")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cpu" if args.device == "cpu" else ("cuda" if (args.device == "cuda" or torch.cuda.is_available()) else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else output_dir / "train_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    train_rows = read_jsonl(Path(args.train_file))
    dev_rows = read_jsonl(Path(args.dev_file))

    tokenizer = AutoTokenizer.from_pretrained(args.init_model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.init_model_dir, local_files_only=True)
    model.config.dropout_rate = args.dropout
    if getattr(model.config, "attention_dropout", None) is not None:
        model.config.attention_dropout = args.dropout
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)

    dataset = FillDataset(train_rows, tokenizer, args.max_input_len, args.max_target_len)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                        collate_fn=lambda b: collate_batch(b, tokenizer.pad_token_id))
    if args.optimizer == "adafactor":
        optimizer = Adafactor(model.parameters(), lr=args.lr, eps=(1e-30, 1e-3), clip_threshold=1.0,
                              decay_rate=-0.8, beta1=None, weight_decay=args.weight_decay,
                              scale_parameter=False, relative_step=False, warmup_init=False)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(1, (len(loader) + args.grad_accum - 1) // args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda" and not use_bf16)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=args.label_smoothing) if args.label_smoothing > 0 else None

    best_em, best_bleu, best_epoch, bad_epochs = -1.0, -1.0, 0, 0
    epoch_history = []
    start_time = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        epoch_loss, epoch_batches = 0.0, 0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if criterion is None:
                    out = model(**batch, use_cache=False)
                    loss = out.loss / args.grad_accum
                else:
                    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                                labels=batch["labels"], use_cache=False)
                    logits = out.logits
                    loss = criterion(logits.view(-1, logits.size(-1)), batch["labels"].view(-1)) / args.grad_accum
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
        metrics, dev_predictions = evaluate(model, tokenizer, [dict(r) for r in dev_rows], device,
                                            args.max_input_len, args.eval_batch_size, args.num_beams, args.max_new_tokens,
                                            parse_mode=args.parse_mode)
        em = metrics["accuracy_expected"] if metrics["accuracy_expected"] is not None else -1.0
        bleu = metrics["bleu1"]["macro"] if metrics["bleu1"]["macro"] is not None else -1.0
        event = {
            "epoch": epoch, "train_loss": round(train_loss, 6),
            "dev_accuracy_valid": metrics["accuracy_valid"],
            "dev_accuracy_expected": metrics["accuracy_expected"],
            "dev_bleu1": metrics["bleu1"], "seconds": round(time.time() - start_time, 2),
        }
        epoch_history.append(event)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)

        if args.save_every_epoch and epoch >= args.save_from_epoch:
            ep_dir = output_dir / f"epoch_{epoch}"
            model.save_pretrained(ep_dir, safe_serialization=False)
            tokenizer.save_pretrained(ep_dir)
        improved = (em > best_em) or (em == best_em and bleu > best_bleu)
        if improved:
            best_em, best_bleu, best_epoch, bad_epochs = em, bleu, epoch, 0
            model.save_pretrained(output_dir, safe_serialization=False)
            tokenizer.save_pretrained(output_dir)
            write_json(output_dir / "dev_metrics.json", {"epoch": epoch, **metrics})
            write_jsonl(output_dir / "dev_predictions.jsonl", dev_predictions)
        else:
            bad_epochs += 1
            if bad_epochs >= args.early_stop_patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break
        model.train()

    config = {
        "run_name": args.run_name or output_dir.name,
        "init_model_dir": str(Path(args.init_model_dir).resolve()),
        "args": vars(args),
        "best_epoch": best_epoch, "best_dev_accuracy_expected": best_em,
        "best_dev_bleu1_macro": best_bleu, "epoch_history": epoch_history,
        "device": str(device),
    }
    write_json(output_dir / "training_config.json", config)
    final_metrics = {}
    if (output_dir / "config.json").exists():
        tokenizer2 = AutoTokenizer.from_pretrained(output_dir, local_files_only=True)
        model2 = AutoModelForSeq2SeqLM.from_pretrained(output_dir, local_files_only=True).to(device)
        final_metrics, final_predictions = evaluate(model2, tokenizer2, [dict(r) for r in dev_rows], device,
                                                    args.max_input_len, args.eval_batch_size, args.num_beams, args.max_new_tokens,
                                                    parse_mode=args.parse_mode)
        write_json(output_dir / "dev_metrics.json", {"epoch": best_epoch, **final_metrics})
        write_jsonl(output_dir / "dev_predictions.jsonl", final_predictions)
    print("done", json.dumps({"best_epoch": best_epoch, "best_dev_em": best_em, "best_dev_bleu": best_bleu}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
