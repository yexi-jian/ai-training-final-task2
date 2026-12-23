"""Evaluate a fill-blank checkpoint on the dev split with configurable decoding.

Reads our local data/processed/fill_dev.jsonl (prompt + gold) and prints EM /
BLEU-1. test labels are never loaded here.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import PROCESSED, read_jsonl, write_json, write_jsonl
from scoring import bleu1_scores, score_fill_prediction
from eval_utils import generate_and_parse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", choices=("dev",), default="dev")
    ap.add_argument("--data-file", type=str, default=None,
                    help="jsonl file with prompt/blank_count/accepted_per_blank (default: fill_dev.jsonl)")
    ap.add_argument("--repair-length", action="store_true",
                    help="pad/truncate prediction list to blank_count (constrained decoding fallback)")
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--label", type=str, default="")
    args = ap.parse_args()

    data_path = Path(args.data_file) if args.data_file else (PROCESSED / "fill_dev.jsonl")
    rows = read_jsonl(data_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True)
    model.to(device)
    model.eval()

    preds = generate_and_parse(
        model, tokenizer, rows, device,
        max_input_len=args.max_input_len,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens or None,
    )

    pred_by_id = {}
    length_valid = 0
    for row, (prediction, raw, err) in zip(rows, preds):
        if isinstance(prediction, list) and len(prediction) == len(row["accepted_per_blank"]):
            length_valid += 1
        if args.repair_length and isinstance(prediction, list) and len(prediction) != len(row["accepted_per_blank"]):
            k = len(row["accepted_per_blank"])
            prediction = list(prediction[:k]) + [""] * max(0, k - len(prediction))
        if prediction is None:
            score, reason = None, err or "parse_error"
        else:
            score, reason, _ = score_fill_prediction(
                prediction, row["accepted_per_blank"], row.get("subject")
            )
        pred_by_id[row["id"]] = {
            "id": row["id"],
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": row["blank_count"],
            "prediction": prediction,
            "raw_generation": raw,
            "score": score,
            "loss_reason": reason,
        }

    correct = sum(1 for r in pred_by_id.values() if r["score"] == 1)
    valid = sum(1 for r in pred_by_id.values() if r["score"] is not None)
    bleu = bleu1_scores(rows, pred_by_id)
    result = {
        "label": args.label,
        "model_dir": args.model_dir,
        "data_file": str(data_path),
        "repair_length": bool(args.repair_length),
        "decoding": {
            "max_input_len": args.max_input_len,
            "batch_size": args.batch_size,
            "num_beams": args.num_beams,
            "length_penalty": args.length_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": args.max_new_tokens or None,
        },
        "expected": len(rows),
        "valid": valid,
        "length_valid": length_valid,
        "length_valid_rate": round(length_valid / len(rows), 6) if rows else None,
        "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / len(rows), 6),
        "coverage": round(valid / len(rows), 6),
        "bleu1": bleu,
        "seconds": round(time.time() - t0, 2),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        write_json(Path(args.output), result)
        write_jsonl(Path(args.output).with_suffix(".pred.jsonl"), [pred_by_id[r["id"]] for r in rows])


if __name__ == "__main__":
    main()
