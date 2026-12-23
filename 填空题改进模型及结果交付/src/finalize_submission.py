"""Score frozen fill-blank predictions and write an official 9996-id file.

This is the ONLY test-time script that reads test labels, and it must be run
after predictions are frozen. It mirrors the baseline official submission
structure: model_id/model_version/run_id/split/config/summary/task2_metrics/
predictions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import PREDICTIONS, PROCESSED, RESULTS, read_jsonl, write_json, write_jsonl
from scoring import bleu1_scores, build_official_summary, score_fill_prediction


def load_fill_predictions(path: Path) -> dict[str, list[Any] | None]:
    out: dict[str, list[Any] | None] = {}
    if path.suffix.lower() == ".jsonl":
        for row in read_jsonl(path):
            out[row["id"]] = row.get("prediction")
        return out
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc["predictions"] if isinstance(doc, dict) else doc
    for row in rows:
        out[row["id"]] = row.get("prediction")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True,
                    help="jsonl of {id, prediction} or official JSON with predictions")
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-id", default="mt5-base-zh-fill")
    ap.add_argument("--model-version", default="improved")
    ap.add_argument("--run-id", default="run01")
    ap.add_argument("--config", default=None,
                    help="optional JSON file merged into the output config")
    ap.add_argument("--scored-jsonl", default=None)
    args = ap.parse_args()

    fill_inputs = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
    fill_labels = {r["id"]: r for r in read_jsonl(PROCESSED / "fill_test_labels.jsonl")}
    official_meta = read_jsonl(PROCESSED / "official_test_meta.jsonl")
    meta_by_id = {m["id"]: m for m in official_meta}
    in_by_id = {r["id"]: r for r in fill_inputs}
    preds = load_fill_predictions(Path(args.predictions))

    fill_rows: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    for r in fill_inputs:
        qid = r["id"]
        label = fill_labels[qid]
        meta = meta_by_id[qid]
        subject = meta.get("subject")
        pred = preds.get(qid)
        score, reason, matches = score_fill_prediction(
            pred, label["accepted_per_blank"], subject
        )
        row = {
            "id": qid,
            "question_type": "fill_blank",
            "subject": subject,
            "school_stage": meta.get("school_stage"),
            "grade": meta.get("grade"),
            "blank_count": int(label["blank_count"]),
            "canonical_prediction": label["canonical_prediction"],
            "accepted_per_blank": label["accepted_per_blank"],
            "prediction": pred,
            "score": score,
            "loss_reason": reason,
            "per_blank_matches": matches,
        }
        fill_rows.append(row)
        scored_rows.append(row)

    record_by_id = {
        r["id"]: {
            "prediction": r["prediction"],
            "score": r["score"],
            "loss_reason": r["loss_reason"],
        }
        for r in fill_rows
    }
    records: list[dict[str, Any]] = []
    for meta in official_meta:
        qid = meta["id"]
        qtype = meta["question_type"]
        if qtype == "fill_blank":
            r = record_by_id[qid]
            records.append({
                "id": qid,
                "prediction": r["prediction"],
                "score": r["score"],
                "loss_reason": r["loss_reason"],
            })
        else:
            records.append({
                "id": qid,
                "prediction": None,
                "score": None,
                "loss_reason": "not_attempted",
            })

    summary, extra = build_official_summary(official_meta, records)
    bleu = bleu1_scores(fill_rows, record_by_id)
    expected_all = extra["fill_expected"]
    fill_valid = extra["fill_valid"]
    fill_correct = extra["fill_correct"]
    task2_metrics = {
        "fill_em": summary["by_type"]["fill_blank"]["accuracy"],
        "fill_em_expected": round(fill_correct / expected_all, 6) if expected_all else None,
        "fill_expected_all": expected_all,
        "fill_valid": fill_valid,
        "fill_correct": fill_correct,
        "fill_bleu1": bleu,
    }
    config: dict[str, Any] = {
        "prompt_version": "fill_mt5_prompt_v1",
        "scoring": {
            "normalization": "NFKC + whitespace (math: remove whitespace and common LaTeX spacing)",
            "metric": "EM(valid) + EM(expected/all) + char-unigram BLEU-1 (macro/strict/corpus)",
        },
        "test_labels_loaded": True,
    }
    if args.config:
        extra_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        if isinstance(extra_cfg, dict):
            config.update(extra_cfg)

    doc = {
        "model_id": args.model_id,
        "model_version": args.model_version,
        "run_id": args.run_id,
        "split": "test",
        "config": config,
        "summary": summary,
        "task2_metrics": task2_metrics,
        "predictions": records,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, doc)
    scored_path = Path(args.scored_jsonl) if args.scored_jsonl else PREDICTIONS / "fill_test_predictions_scored.jsonl"
    write_jsonl(scored_path, scored_rows)
    write_json(RESULTS / "test_fill_metrics.json", {
        "model_id": args.model_id,
        "model_version": args.model_version,
        "run_id": args.run_id,
        "task2_metrics": task2_metrics,
        "summary_core": {
            "expected": summary["expected"],
            "attempted": summary["attempted"],
            "valid": summary["valid"],
            "correct": summary["correct"],
            "incorrect": summary["incorrect"],
            "anomalies": summary["anomalies"],
            "coverage": summary["coverage"],
            "accuracy": summary["accuracy"],
            "anomaly_by_reason": summary.get("anomaly_by_reason"),
        },
        "by_subject": summary.get("by_subject"),
        "by_stage": summary.get("by_stage"),
    })
    print(json.dumps({
        "output": str(out),
        "task2_metrics": task2_metrics,
        "summary_core": {
            "expected": summary["expected"],
            "attempted": summary["attempted"],
            "valid": summary["valid"],
            "correct": summary["correct"],
            "incorrect": summary["incorrect"],
            "anomalies": summary["anomalies"],
            "coverage": summary["coverage"],
            "accuracy": summary["accuracy"],
            "anomaly_by_reason": summary.get("anomaly_by_reason"),
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
