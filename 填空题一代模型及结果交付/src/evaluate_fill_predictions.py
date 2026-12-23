"""Evaluate fill-blank predictions on dev or test with EM and BLEU-1."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

from common import PROCESSED, RESULTS, read_json, read_jsonl, write_json
from scoring import bleu1_scores, score_fill_prediction


def load_predictions(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json" or (path.suffix.lower() != ".jsonl" and text.lstrip().startswith("{")):
        value = json.loads(text)
        if isinstance(value, dict) and "predictions" in value:
            return list(value["predictions"])
        if isinstance(value, list):
            return list(value)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    if args.split == "dev":
        inputs_rows = read_jsonl(PROCESSED / "fill_dev.jsonl")
        labels = {
            row["id"]: {
                "id": row["id"],
                "blank_count": row["blank_count"],
                "canonical_prediction": row["canonical_prediction"],
                "accepted_per_blank": row["accepted_per_blank"],
            }
            for row in inputs_rows
        }
    else:
        inputs_rows = read_jsonl(PROCESSED / "fill_test_inputs.jsonl")
        labels = {
            row["id"]: row
            for row in read_jsonl(PROCESSED / "fill_test_labels.jsonl")
        }

    pred_rows = load_predictions(Path(args.predictions))
    pred_by_id = {row["id"]: row for row in pred_rows}
    meta_by_id = {row["id"]: row for row in inputs_rows}

    computed: list[dict[str, Any]] = []
    for qid, label in labels.items():
        meta = meta_by_id[qid]
        rec = pred_by_id.get(qid)
        if rec is None:
            computed.append(
                {
                    "id": qid,
                    "question_type": "fill_blank",
                    "subject": meta.get("subject"),
                    "school_stage": meta.get("school_stage"),
                    "prediction": None,
                    "score": None,
                    "loss_reason": "missing_prediction",
                }
            )
            continue
        score, loss_reason, _ = score_fill_prediction(
            rec.get("prediction"),
            label["accepted_per_blank"],
            meta.get("subject"),
        )
        computed.append(
            {
                "id": qid,
                "question_type": "fill_blank",
                "subject": meta.get("subject"),
                "school_stage": meta.get("school_stage"),
                "prediction": rec.get("prediction"),
                "score": score,
                "loss_reason": loss_reason,
            }
        )

    predictions_by_id = {row["id"]: row for row in computed}
    correct = sum(1 for row in computed if row["score"] == 1)
    valid = sum(1 for row in computed if row["score"] is not None)
    expected = len(computed)
    bleu_rows = []
    for qid, label in labels.items():
        meta = meta_by_id[qid]
        bleu_rows.append(
            {
                **meta,
                **label,
            }
        )
    bleu = bleu1_scores(bleu_rows, predictions_by_id)
    by_subject: dict[str, dict[str, Any]] = {}
    for subject in sorted({row.get("subject") or "" for row in computed}):
        subset = [row for row in computed if (row.get("subject") or "") == subject]
        sub_valid = sum(1 for row in subset if row["score"] is not None)
        sub_correct = sum(1 for row in subset if row["score"] == 1)
        by_subject[subject] = {
            "expected": len(subset),
            "valid": sub_valid,
            "correct": sub_correct,
            "accuracy": round(sub_correct / sub_valid, 6) if sub_valid else None,
        }
    result = {
        "split": args.split,
        "expected": expected,
        "valid": valid,
        "correct": correct,
        "coverage": round(valid / expected, 6) if expected else 0.0,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / expected, 6) if expected else None,
        "bleu1": bleu,
        "by_subject": by_subject,
    }
    output_path = Path(args.output) if args.output else RESULTS / f"fill_{args.split}_eval.json"
    write_json(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
