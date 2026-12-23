"""Validate a fill-blank official submission and recompute its summary."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common import PREDICTIONS, PROCESSED, read_json, read_jsonl
from scoring import ABNORMAL_REASONS, bleu1_scores, build_official_summary, score_fill_prediction


def validate(path: Path) -> tuple[bool, dict[str, Any]]:
    problems: list[str] = []
    doc = read_json(path)
    meta = read_jsonl(PROCESSED / "official_test_meta.jsonl")
    test_inputs = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
    test_labels = {row["id"]: row for row in read_jsonl(PROCESSED / "fill_test_labels.jsonl")}

    expected_ids = [row["id"] for row in meta]
    if len(expected_ids) != len(set(expected_ids)):
        problems.append("official meta has duplicate ids")
    if len(expected_ids) != 9996:
        problems.append(f"official meta has {len(expected_ids)} ids, expected 9996")
    for field in ("model_id", "model_version", "run_id", "split", "config", "summary", "predictions"):
        if field not in doc:
            problems.append(f"missing top-level field: {field}")
    records = doc.get("predictions", [])
    record_by_id = {rec.get("id"): rec for rec in records}
    if len(records) != len(expected_ids):
        problems.append(f"predictions count {len(records)} != expected {len(expected_ids)}")
    if len(record_by_id) != len(records):
        problems.append("duplicate ids in predictions")
    missing = set(expected_ids) - set(record_by_id)
    extra = set(record_by_id) - set(expected_ids)
    if missing:
        problems.append(f"missing ids: {len(missing)}")
    if extra:
        problems.append(f"unexpected ids: {len(extra)}")

    meta_by_id = {row["id"]: row for row in meta}
    for qid, rec in record_by_id.items():
        meta_row = meta_by_id.get(qid)
        if meta_row is None:
            continue
        prediction = rec.get("prediction")
        score = rec.get("score")
        reason = rec.get("loss_reason")
        if meta_row["question_type"] != "fill_blank":
            if prediction is not None or score is not None or reason != "not_attempted":
                problems.append(f"{qid}: choice record must be prediction=null, score=null, loss_reason=not_attempted")
            continue
        if qid not in test_labels:
            problems.append(f"{qid}: fill record has no test key")
            continue
        label = test_labels[qid]
        if score in (0, 1):
            if not isinstance(prediction, list) or len(prediction) != len(label["accepted_per_blank"]):
                problems.append(f"{qid}: valid record has wrong prediction shape")
                continue
            computed, computed_reason, _ = score_fill_prediction(
                prediction,
                label["accepted_per_blank"],
                meta_row.get("subject"),
            )
            if computed != score:
                problems.append(f"{qid}: score {score} != recomputed {computed}")
            expected_reason = None if computed == 1 else "incorrect"
            if reason != expected_reason:
                problems.append(f"{qid}: loss_reason {reason!r} != {expected_reason!r}")
        else:
            if reason not in ABNORMAL_REASONS:
                problems.append(f"{qid}: invalid anomaly loss_reason {reason!r}")
            if score is not None:
                problems.append(f"{qid}: anomaly has non-null score")

    recomputed, extra = build_official_summary(meta, records)
    if doc.get("summary") != recomputed:
        problems.append("summary does not match recomputed summary")

    fill_input_by_id = {row["id"]: row for row in test_inputs}
    fill_rows = []
    full_predictions = {rec["id"]: rec for rec in records}
    for qid, label in test_labels.items():
        fill_rows.append({**fill_input_by_id[qid], **label})
    predictions_for_bleu = {}
    for rec in records:
        if rec.get("id") in test_labels:
            predictions_for_bleu[rec["id"]] = rec
    bleu = bleu1_scores(fill_rows, predictions_for_bleu)
    task2 = doc.get("task2_metrics") or {}
    if task2:
        if task2.get("fill_bleu1") != bleu:
            problems.append("task2 fill_bleu1 does not match recomputed BLEU-1")
        for key in ("fill_em", "fill_em_expected", "fill_correct", "fill_valid", "fill_expected_all"):
            if key in task2 and task2[key] != {
                "fill_em": extra["fill_accuracy"],
                "fill_em_expected": round(extra["fill_correct"] / extra["fill_expected"], 6) if extra["fill_expected"] else None,
                "fill_correct": extra["fill_correct"],
                "fill_valid": extra["fill_valid"],
                "fill_expected_all": extra["fill_expected"],
            }[key]:
                problems.append(f"task2 {key} mismatch")

    result = {
        "status": "PASS" if not problems else "FAIL",
        "file": str(path),
        "total_ids": len(records),
        "fill_ids": len(test_labels),
        "fill_valid": extra["fill_valid"],
        "fill_correct": extra["fill_correct"],
        "fill_bleu1": bleu,
        "problems": problems[:50],
        "problem_count": len(problems),
    }
    return not problems, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default=None)
    args = parser.parse_args()
    path = Path(args.file) if args.file else next(PREDICTIONS.glob("Predictions_*.json"), None)
    if path is None:
        raise SystemExit("no submission file found")
    ok, result = validate(path)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
