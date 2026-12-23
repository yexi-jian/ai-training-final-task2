# -*- coding: utf-8 -*-
"""BERT 选择题模型：单选/多选共用的 MultipleChoice 编码与评估。

单选：logits 做 softmax，CrossEntropy。
多选：logits 做 sigmoid，多标签 BCE；阈值下集合完全匹配算 Exact Match。
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForMultipleChoice, AutoTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ChoiceDataset(Dataset):
    def __init__(self, examples: list[dict[str, Any]], tokenizer, max_length: int = 384,
                 max_options: int = 5, task: str = "single"):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_options = max_options
        self.task = task
        for ex in examples:
            if len(ex["options"]) > max_options:
                raise ValueError(f"{ex['id']}: 选项数 {len(ex['options'])} > {max_options}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        ex = self.examples[idx]
        n = len(ex["options"])
        choices = list(ex["options"]) + [""] * (self.max_options - n)
        enc = self.tokenizer(
            [ex["question"]] * self.max_options,
            choices,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "option_mask": torch.tensor([True] * n + [False] * (self.max_options - n), dtype=torch.bool),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"]
        if self.task == "single":
            item["labels"] = torch.tensor(ex["answer_index"], dtype=torch.long)
        else:
            label = list(ex.get("label") or [0] * n)
            label = (label + [0] * self.max_options)[: self.max_options]
            item["labels"] = torch.tensor(label, dtype=torch.float)
        return item


def make_collate():
    def collate(batch):
        return {key: torch.stack([b[key] for b in batch], dim=0) for key in batch[0]}

    return collate


def load_model_and_tokenizer(model_name_or_path: str, local_files_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    model = AutoModelForMultipleChoice.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    return model, tokenizer


@torch.no_grad()
def evaluate(model, dataloader, device, task: str = "single", threshold: float = 0.5) -> dict[str, Any]:
    model.eval()
    total = 0
    correct = 0
    all_logits, all_labels, all_masks = [], [], []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop("labels")
        option_mask = batch.pop("option_mask")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**batch).logits
        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_masks.append(option_mask.detach().cpu())
        if task == "single":
            preds = logits.masked_fill(~option_mask, -1e4).argmax(dim=-1)
            correct += (preds == labels).sum().item()
        else:
            probs = torch.sigmoid(logits)
            preds = (probs >= threshold) & option_mask
            gold = (labels >= 0.5) & option_mask
            correct += (preds == gold).all(dim=-1).sum().item()
        total += labels.shape[0]

    logits = torch.cat(all_logits) if all_logits else torch.empty(0)
    labels = torch.cat(all_labels) if all_labels else torch.empty(0)
    masks = torch.cat(all_masks) if all_masks else torch.empty(0, dtype=torch.bool)
    if task == "single":
        pred_idx = logits.masked_fill(~masks, -1e4).argmax(dim=-1) if logits.numel() else logits
        probs = torch.softmax(logits.masked_fill(~masks, -1e4), dim=-1) if logits.numel() else logits
    else:
        probs = torch.sigmoid(logits)
        pred_idx = ((probs >= threshold) & masks) if logits.numel() else logits
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "logits": logits,
        "labels": labels,
        "masks": masks,
        "probs": probs,
        "pred_idx": pred_idx,
    }
