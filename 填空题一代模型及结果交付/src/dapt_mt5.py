"""Lightweight domain-adaptive denoising pretraining for the fill branch.

Only the official training split question text (no answers and no test text) is
used. A fraction of tokens is replaced with the tokenizer's unk token, and the
model is trained to reconstruct the original text. This is a secondary
pretraining stage before the supervised fill-blank fine-tuning.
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
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.optimization import Adafactor

from common import LOGS, write_json, read_jsonl


class DenoiseDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int, seed: int) -> None:
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.unk_id = tokenizer.unk_token_id
        self.seed = seed
        self.items: list[torch.Tensor] = []
        self.masked_sources: list[torch.Tensor] = []
        rng = random.Random(seed)
        for index, row in enumerate(rows):
            ids = tokenizer(
                row["text"],
                max_length=max_len,
                truncation=True,
                add_special_tokens=True,
            )["input_ids"]
            if len(ids) < 4:
                continue
            source = list(ids)
            # Mask tokens except the final EOS.
            for i in range(len(source) - 1):
                if rng.random() < 0.15:
                    source[i] = self.unk_id
            if source == ids:
                source[max(0, len(source) - 2)] = self.unk_id
            self.items.append(torch.tensor(ids, dtype=torch.long))
            self.masked_sources.append(torch.tensor(source, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.masked_sources[index],
            "labels": self.items[index],
        }


def collate(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    max_in = max(len(item["input_ids"]) for item in batch)
    max_out = max(len(item["labels"]) for item in batch)
    input_ids = torch.full((len(batch), max_in), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_out), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        input_ids[i, : len(item["input_ids"])] = item["input_ids"]
        labels[i, : len(item["labels"])] = item["labels"]
    return {
        "input_ids": input_ids,
        "attention_mask": (input_ids != pad_id).long(),
        "labels": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--train-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--log-file", type=str, default=str(LOGS / "dapt_train_log.jsonl"))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)
    rows = read_jsonl(Path(args.train_file))
    dataset = DenoiseDataset(rows, tokenizer, args.max_len, args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = Adafactor(
        model.parameters(),
        lr=args.lr,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=0.01,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )
    use_bf16 = False
    if device.type == "cuda":
        try:
            use_bf16 = torch.cuda.is_bf16_supported()
        except Exception:
            use_bf16 = False
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not use_bf16)
    model.train()
    start = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        batches = 0
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(**batch, use_cache=False).loss / args.grad_accum
            if use_bf16:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            total += float(loss.detach().item()) * args.grad_accum
            batches += 1
            if step % args.grad_accum == 0 or step == len(loader):
                if use_bf16:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()
                else:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad()
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{len(loader)} loss {total/max(1,batches):.4f}", flush=True)
        event = {
            "epoch": epoch,
            "train_loss": round(total / max(1, batches), 6),
            "rows": len(dataset),
            "seconds": round(time.time() - start, 2),
        }
        history.append(event)
        Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.log_file).open("a", encoding="utf-8").write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)

    model.save_pretrained(args.output_dir, safe_serialization=False)
    tokenizer.save_pretrained(args.output_dir)
    write_json(
        Path(args.output_dir) / "dapt_config.json",
        {
            "base_model": str(Path(args.model_dir).resolve()),
            "args": vars(args),
            "history": history,
            "rows_used": len(dataset),
            "objective": "token-masking denoising (mT5 enc-dec reconstruction)",
        },
    )
    print("saved", args.output_dir, flush=True)


if __name__ == "__main__":
    main()
