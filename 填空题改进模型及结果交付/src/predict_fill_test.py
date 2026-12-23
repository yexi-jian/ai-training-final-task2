"""Generate fill-blank test predictions (label-free) and write the official file.

This script NEVER loads test labels. Scoring is done afterwards by
evaluate_fill_predictions.py once predictions are frozen.
"""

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

from common import (
    PREDICTIONS,
    PROCESSED,
    RESULTS,
    generation_limit,
    parse_model_output,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--repair-length", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--pred-jsonl", type=str, default=None)
    parser.add_argument("--meta-out", type=str, default=None)
    args = parser.parse_args()

    config = read_json(Path(args.config))
    model_id = config.get("model_id", "mt5-base-zh-fill")
    model_version = config.get("model_version", "v1")
    run_id = config.get("run_id", "run01")
    model_dir = args.model_dir or config["model_dir"]

    test_inputs = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
    official_meta = read_jsonl(PROCESSED / "official_test_meta.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.config.use_cache = True
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    device = next(model.parameters()).device

    t0 = time.time()
    generated: list[dict[str, Any]] = []
    for start in range(0, len(test_inputs), args.batch_size):
        chunk = test_inputs[start:start + args.batch_size]
        enc = tokenizer(
            [r["prompt"] for r in chunk],
            max_length=args.max_input_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        limit = args.max_new_tokens or generation_limit(
            max(int(r["blank_count"]) for r in chunk)
        )
        with torch.inference_mode():
            ids = model.generate(
                **enc,
                max_new_tokens=limit,
                num_beams=args.num_beams,
                early_stopping=True,
            )
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for row, text in zip(chunk, texts):
            generated.append(
                {
                    "id": row["id"],
                    "question_type": row["question_type"],
                    "subject": row.get("subject"),
                    "school_stage": row.get("school_stage"),
                    "blank_count": int(row["blank_count"]),
                    "raw_generation": text,
                }
            )
        print(f"generated {min(start + args.batch_size, len(test_inputs))}/{len(test_inputs)}", flush=True)

    pred_rows: list[dict[str, Any]] = []
    for g in generated:
        prediction, err = parse_model_output(g["raw_generation"])
        repaired = False
        k = g["blank_count"]
        if prediction is not None and len(prediction) != k and args.repair_length:
            repaired = True
            if len(prediction) < k:
                prediction = prediction + [""] * (k - len(prediction))
            else:
                prediction = prediction[:k]
        rec = {
            **g,
            "prediction": prediction,
            "parse_error": err,
            "repaired_length": repaired,
        }
        pred_rows.append(rec)

    by_id = {r["id"]: r for r in pred_rows}
    records = []
    for meta in official_meta:
        qid = meta["id"]
        if meta["question_type"] == "fill_blank":
            rec = by_id[qid]
            records.append(
                {
                    "id": qid,
                    "prediction": rec["prediction"],
                    "score": None,
                    "loss_reason": "not_evaluated",
                }
            )
        else:
            records.append(
                {"id": qid, "prediction": None, "score": None, "loss_reason": "not_attempted"}
            )

    doc = {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "split": "test",
        "config": {
            "prompt_version": "fill_mt5_prompt_v1",
            "decoding": (
                f"beam={args.num_beams}; max_input_len={args.max_input_len}; "
                f"max_new_tokens={args.max_new_tokens or 'dynamic'}; "
                f"repair_length={args.repair_length}"
            ),
            "model_dir": model_dir,
            "test_input_len": args.max_input_len,
            "fill_predictions_file": str(PREDICTIONS / "fill_test_predictions.jsonl"),
        },
        "summary": {
            "note": "predictions only; run evaluate_fill_predictions.py for scoring",
            "expected": len(official_meta),
            "fill_expected": len(test_inputs),
            "fill_coverage": round(sum(1 for r in pred_rows if r["prediction"] is not None) / len(pred_rows), 6),
            "fill_valid_length": round(sum(1 for r in pred_rows if isinstance(r["prediction"], list) and len(r["prediction"]) == r["blank_count"]) / len(pred_rows), 6),
        },
        "predictions": records,
    }
    output_path = Path(args.output) if args.output else PREDICTIONS / f"Predictions_{model_id}_{run_id}.json"
    pred_jsonl_path = Path(args.pred_jsonl) if args.pred_jsonl else PREDICTIONS / "fill_test_predictions.jsonl"
    meta_path = Path(args.meta_out) if args.meta_out else RESULTS / "fill_test_run_metadata.json"
    write_json(output_path, doc)
    write_jsonl(pred_jsonl_path, pred_rows)
    write_json(meta_path, {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "test_file": str(output_path),
        "pred_jsonl": str(pred_jsonl_path),
        "config": doc["config"],
        "seconds": round(time.time() - t0, 2),
    })
    print(json.dumps(doc["summary"], ensure_ascii=False, indent=2), flush=True)
    print("wrote", output_path, flush=True)


if __name__ == "__main__":
    main()
