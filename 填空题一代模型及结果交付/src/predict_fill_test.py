"""Generate fill-blank test predictions and write the official test file."""

from __future__ import annotations

import argparse
import json
import os
import sys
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
from scoring import bleu1_scores, build_official_summary, score_fill_prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parents[1] / "configs" / "fill_baseline.json"))
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--max-input-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--repair-length", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--batch-questions", type=int, default=None)
    args = parser.parse_args()

    config = read_json(Path(args.config))
    model_id = config.get("model_id", "mt5-base-zh-fill")
    model_version = config.get("model_version", "v1")
    run_id = config.get("run_id", "run01")
    model_dir = args.model_dir or config["model_dir"]
    max_input_len = args.max_input_len
    num_beams = args.num_beams
    batch_size = args.batch_questions or args.batch_size
    max_new_tokens = args.max_new_tokens

    test_inputs = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
    test_labels = {row["id"]: row for row in read_jsonl(PROCESSED / "fill_test_labels.jsonl")}
    official_meta = read_jsonl(PROCESSED / "official_test_meta.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir, local_files_only=True)
    model.config.use_cache = True
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    generated_by_id: dict[str, dict[str, Any]] = {}
    for start in range(0, len(test_inputs), batch_size):
        chunk = test_inputs[start : start + batch_size]
        encoded = tokenizer(
            [row["prompt"] for row in chunk],
            max_length=max_input_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        device = next(model.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}
        limit = max_new_tokens or generation_limit(max(int(row["blank_count"]) for row in chunk))
        with torch.inference_mode():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=limit,
                num_beams=num_beams,
                early_stopping=True,
            )
        texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        for row, text in zip(chunk, texts):
            generated_by_id[row["id"]] = {"raw_generation": text, **row}
        print(f"generated {min(start + batch_size, len(test_inputs))}/{len(test_inputs)}", flush=True)

    # Labels are first used here, after all model calls have finished.
    predictions_by_id: dict[str, dict[str, Any]] = {}
    fill_records: list[dict[str, Any]] = []
    for row in test_inputs:
        qid = row["id"]
        raw = generated_by_id[qid]["raw_generation"]
        prediction, err = parse_model_output(raw)
        repaired = False
        if prediction is None:
            loss_reason = err or "parse_error"
            score = None
        else:
            if len(prediction) != int(row["blank_count"]):
                if args.repair_length:
                    repaired = True
                    if len(prediction) < int(row["blank_count"]):
                        prediction = prediction + [""] * (int(row["blank_count"]) - len(prediction))
                    else:
                        prediction = prediction[: int(row["blank_count"])]
                else:
                    loss_reason = "invalid_format"
                    score = None
                    predictions_by_id[qid] = {
                        "id": qid,
                        "question_type": row["question_type"],
                        "subject": row.get("subject"),
                        "school_stage": row.get("school_stage"),
                        "blank_count": row["blank_count"],
                        "prediction": prediction,
                        "raw_generation": raw,
                        "score": None,
                        "loss_reason": "invalid_format",
                        "repaired_length": repaired,
                    }
                    fill_records.append(predictions_by_id[qid])
                    continue
            labels = test_labels[qid]
            score, loss_reason, _ = score_fill_prediction(
                prediction,
                labels["accepted_per_blank"],
                row.get("subject"),
            )
        record = {
            "id": qid,
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": row["blank_count"],
            "prediction": prediction,
            "raw_generation": raw,
            "score": score,
            "loss_reason": loss_reason,
            "repaired_length": repaired,
        }
        predictions_by_id[qid] = record
        fill_records.append(record)

    # Full official file: fill predictions plus not-attempted choice records.
    records: list[dict[str, Any]] = []
    for meta in official_meta:
        qid = meta["id"]
        if meta["question_type"] == "fill_blank":
            rec = predictions_by_id[qid]
            records.append(
                {
                    "id": qid,
                    "prediction": rec["prediction"],
                    "score": rec["score"],
                    "loss_reason": rec["loss_reason"],
                }
            )
        else:
            records.append(
                {
                    "id": qid,
                    "prediction": None,
                    "score": None,
                    "loss_reason": "not_attempted",
                }
            )

    summary, extra = build_official_summary(official_meta, records)
    fill_rows_for_bleu = []
    for row in test_inputs:
        label = test_labels[row["id"]]
        fill_rows_for_bleu.append({**row, **label})
    bleu = bleu1_scores(fill_rows_for_bleu, predictions_by_id)

    task2_metrics = {
        "fill_em": extra["fill_accuracy"],
        "fill_em_expected": (
            round(extra["fill_correct"] / extra["fill_expected"], 6)
            if extra["fill_expected"]
            else None
        ),
        "fill_expected_all": extra["fill_expected"],
        "fill_valid": extra["fill_valid"],
        "fill_correct": extra["fill_correct"],
        "fill_bleu1": bleu,
    }

    doc = {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "split": "test",
        "config": {
            "prompt_version": "fill_mt5_prompt_v1",
            "decoding": f"beam={num_beams}; max_input_len={max_input_len}; max_new_tokens={max_new_tokens or 'dynamic'}; repair_length={args.repair_length}",
            "base_model": config.get("base_model"),
            "model_dir": model_dir,
            "test_input_len": max_input_len,
        },
        "summary": summary,
        "task2_metrics": task2_metrics,
        "predictions": records,
    }
    output_path = Path(args.output) if args.output else PREDICTIONS / f"Predictions_{model_id}_{run_id}.json"
    write_json(output_path, doc)
    write_jsonl(PREDICTIONS / "fill_test_predictions.jsonl", fill_records)
    write_json(RESULTS / "fill_test_metrics.json", {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "summary": summary,
        "task2_metrics": task2_metrics,
        "bleu1": bleu,
    })
    write_json(RESULTS / "fill_test_run_metadata.json", {
        "model_id": model_id,
        "model_version": model_version,
        "run_id": run_id,
        "test_file": str(output_path),
        "config": doc["config"],
        "task2_metrics": task2_metrics,
    })
    print("wrote", output_path, flush=True)
    print(json.dumps({"summary": summary, "task2_metrics": task2_metrics}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
