"""Generate fill-blank test predictions for plain-answer checkpoints (label-free)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from common import PROJECT, RESULTS, read_json, read_jsonl, write_json, write_jsonl
from plain_utils import generate_plain, parse_plain_output


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--data-file", default=str(PROJECT / "data" / "plain" / "fill_test_inputs_plain.jsonl"))
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--repair-length", action="store_true")
    ap.add_argument("--output", default=None)
    ap.add_argument("--pred-jsonl", default=None)
    args = ap.parse_args()

    config = read_json(Path(args.config))
    model_id = config.get("model_id", "mt5-base-zh-fill-plain")
    model_version = config.get("model_version", "v1")
    run_id = config.get("run_id", "run01")
    model_dir = args.model_dir or config["model_dir"]

    rows = read_jsonl(Path(args.data_file))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.config.use_cache = True
    model.to(device)
    model.eval()

    generated = generate_plain(
        model, tokenizer, rows, device,
        max_input_len=args.max_input_len,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        max_new_tokens=args.max_new_tokens or None,
        length_penalty=args.length_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
    )

    pred_rows: list[dict[str, Any]] = []
    for row, (pred, raw, err) in zip(rows, generated):
        k = int(row["blank_count"])
        repaired = False
        if args.repair_length and isinstance(pred, list) and len(pred) != k:
            repaired = True
            pred = list(pred[:k]) + [""] * max(0, k - len(pred))
        pred_rows.append({
            "id": row["id"],
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": k,
            "prediction": pred,
            "raw_generation": raw,
            "parse_error": err,
            "repaired_length": repaired,
        })

    pred_jsonl = Path(args.pred_jsonl) if args.pred_jsonl else RESULTS / f"fill_test_plain_predictions_{run_id}.jsonl"
    write_jsonl(pred_jsonl, pred_rows)
    meta = {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "model_dir": model_dir,
        "data_file": args.data_file,
        "pred_jsonl": str(pred_jsonl),
        "config": {
            "prompt_version": "fill_mt5_plain_v1",
            "decoding": {
                "max_input_len": args.max_input_len,
                "batch_size": args.batch_size,
                "num_beams": args.num_beams,
                "max_new_tokens": args.max_new_tokens or None,
                "repair_length": bool(args.repair_length),
            },
        },
        "n": len(pred_rows),
        "valid": sum(1 for r in pred_rows if isinstance(r["prediction"], list)),
        "seconds": round(time.time() - t0, 2),
    }
    write_json(RESULTS / f"fill_test_plain_meta_{run_id}.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
