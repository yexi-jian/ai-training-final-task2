"""Self-consistency (sampled majority vote) test-time prediction, label-free."""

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-samples", type=int, default=9)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repair-length", action="store_true")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rows = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir, local_files_only=True).to(device)
    model.eval()

    records = []
    for start in range(0, len(rows), args.batch_size):
        chunk = rows[start:start + args.batch_size]
        enc = tokenizer([r["prompt"] for r in chunk], max_length=args.max_input_len,
                        truncation=True, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        limit = generation_limit(max(int(r.get("blank_count") or 1) for r in chunk))
        with torch.inference_mode():
            ids = model.generate(**enc, max_new_tokens=limit, num_beams=1, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p,
                                 num_return_sequences=args.num_samples, early_stopping=True)
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for i, row in enumerate(chunk):
            k = int(row["blank_count"])
            samples = texts[i * args.num_samples:(i + 1) * args.num_samples]
            parsed = []
            for t in samples:
                p, _ = parse_model_output(t)
                if isinstance(p, list) and len(p) == k:
                    parsed.append(list(p))
                elif isinstance(p, list) and len(p) != k and args.repair_length:
                    q = list(p)
                    if len(q) < k:
                        q = q + [q[-1] if q else ""] * (k - len(q))
                    else:
                        q = q[:k]
                    parsed.append(q)
            if parsed:
                keys = [json.dumps(p, ensure_ascii=False) for p in parsed]
                key, freq = collections.Counter(keys).most_common(1)[0]
                prediction = json.loads(key)
            else:
                prediction = None
                freq = 0
            records.append({
                "id": row["id"],
                "question_type": row["question_type"],
                "subject": row.get("subject"),
                "school_stage": row.get("school_stage"),
                "blank_count": k,
                "prediction": prediction,
                "vote_freq": freq,
                "num_samples": args.num_samples,
                "num_valid_samples": len(parsed),
            })
        print(f"sc {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    write_jsonl(Path(args.output), records)
    write_json(Path(args.output).with_suffix(".meta.json"), {
        "model_dir": args.model_dir,
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "repair_length": args.repair_length,
        "n": len(records),
        "valid": sum(1 for r in records if r["prediction"] is not None),
        "output": args.output,
    })
    print("wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
