"""Core evaluation loop for plain-answer checkpoints."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import read_jsonl
from plain_utils import generate_plain
from scoring import bleu1_scores, score_fill_prediction


def run_eval(
    model_dir: str,
    data_file: str,
    *,
    repair_length: bool = False,
    max_input_len: int = 1024,
    batch_size: int = 8,
    num_beams: int = 4,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    max_new_tokens: int | None = None,
    label: str = "",
):
    rows = read_jsonl(Path(data_file))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.to(device)
    model.eval()

    preds = generate_plain(
        model, tokenizer, rows, device,
        max_input_len=max_input_len,
        batch_size=batch_size,
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
        repetition_penalty=repetition_penalty,
    )

    pred_by_id = {}
    for row, (pred, raw, err) in zip(rows, preds):
        if isinstance(pred, list) and len(pred) == len(row["accepted_per_blank"]):
            length_valid = True
        else:
            length_valid = False
        if repair_length and isinstance(pred, list) and len(pred) != len(row["accepted_per_blank"]):
            k = len(row["accepted_per_blank"])
            pred = list(pred[:k]) + [""] * max(0, k - len(pred))
        if pred is None:
            score, reason = None, err or "parse_error"
        else:
            score, reason, _ = score_fill_prediction(pred, row["accepted_per_blank"], row.get("subject"))
        pred_by_id[row["id"]] = {
            "id": row["id"],
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": row["blank_count"],
            "prediction": pred,
            "raw_generation": raw,
            "score": score,
            "loss_reason": reason,
            "length_valid": length_valid,
        }

    correct = sum(1 for r in pred_by_id.values() if r["score"] == 1)
    valid = sum(1 for r in pred_by_id.values() if r["score"] is not None)
    length_valid_n = sum(1 for r in pred_by_id.values() if r["length_valid"])
    bleu = bleu1_scores(rows, pred_by_id)
    result = {
        "label": label,
        "model_dir": model_dir,
        "data_file": data_file,
        "repair_length": bool(repair_length),
        "decoding": {
            "max_input_len": max_input_len,
            "batch_size": batch_size,
            "num_beams": num_beams,
            "length_penalty": length_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "repetition_penalty": repetition_penalty,
            "max_new_tokens": max_new_tokens,
        },
        "expected": len(rows),
        "valid": valid,
        "length_valid": length_valid_n,
        "length_valid_rate": round(length_valid_n / len(rows), 6) if rows else None,
        "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / len(rows), 6),
        "coverage": round(valid / len(rows), 6),
        "bleu1": bleu,
        "seconds": round(time.time() - t0, 2),
    }
    return result, [pred_by_id[r["id"]] for r in rows]
