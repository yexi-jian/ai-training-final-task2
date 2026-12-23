"""Probe self-consistency (majority voting over sampled generations) on dev."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import PROCESSED, generation_limit, parse_model_output, read_jsonl, write_json, write_jsonl
from scoring import bleu1_scores, score_fill_prediction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", choices=("dev",), default="dev")
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", default="sc")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rows = read_jsonl(PROCESSED / "fill_dev.jsonl")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True).to(device)
    model.eval()

    records = []
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start:start + args.batch_size]
        enc = tokenizer([r["prompt"] for r in chunk], max_length=args.max_input_len, truncation=True,
                        padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        limit = generation_limit(max(int(r.get("blank_count") or 1) for r in chunk))
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=limit, num_beams=1, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p,
                                 num_return_sequences=args.num_samples, early_stopping=True)
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for i, row in enumerate(chunk):
            samples = texts[i * args.num_samples:(i + 1) * args.num_samples]
            parsed = []
            for t in samples:
                p, _ = parse_model_output(t)
                if isinstance(p, list) and len(p) == int(row["blank_count"]):
                    parsed.append(p)
            if parsed:
                keys = [json.dumps(p, ensure_ascii=False) for p in parsed]
                key = collections.Counter(keys).most_common(1)[0][0]
                prediction = json.loads(key)
                freq = collections.Counter(keys).most_common(1)[0][1]
            else:
                prediction = None
                freq = 0
            if prediction is None:
                score, reason = None, "parse_error"
            else:
                score, reason, _ = score_fill_prediction(prediction, row["accepted_per_blank"], row.get("subject"))
            records.append({
                "id": row["id"], "question_type": row["question_type"], "subject": row.get("subject"),
                "blank_count": row["blank_count"], "prediction": prediction, "score": score,
                "loss_reason": reason, "vote_freq": freq, "num_valid_samples": len(parsed),
            })

    by_id = {r["id"]: r for r in records}
    correct = sum(1 for r in records if r["score"] == 1)
    valid = sum(1 for r in records if r["score"] is not None)
    bleu = bleu1_scores(rows, by_id)
    result = {
        "label": args.label, "model_dir": args.model_dir, "num_samples": args.num_samples,
        "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
        "expected": len(rows), "valid": valid, "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / len(rows), 6), "coverage": round(valid / len(rows), 6),
        "bleu1": bleu,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    write_json(Path(args.output), result)
    write_jsonl(Path(args.output).with_suffix(".pred.jsonl"), records)


if __name__ == "__main__":
    main()
