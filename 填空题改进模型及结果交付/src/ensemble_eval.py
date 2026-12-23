"""Evaluate majority-vote ensembles over several dev prediction files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import read_jsonl, write_json, write_jsonl
from scoring import bleu1_scores, score_fill_prediction


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-file", default=r"E:\中级实训\填空题改进模型及结果交付\data\processed\fill_dev.jsonl")
    ap.add_argument("--pred-files", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--label", default="ensemble")
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    args = ap.parse_args()

    rows = read_jsonl(Path(args.data_file))
    preds_by_file = []
    for f in args.pred_files:
        d = {r["id"]: r for r in read_jsonl(Path(f))}
        preds_by_file.append(d)

    weights = args.weights or [1.0] * len(preds_by_file)
    assert len(weights) == len(preds_by_file)

    pred_by_id = {}
    for row in rows:
        qid = row["id"]
        cands = []
        for d, w in zip(preds_by_file, weights):
            r = d.get(qid)
            if r is None:
                continue
            cands.append((json.dumps(r.get("prediction"), ensure_ascii=False, sort_keys=True), r, w))
        if not cands:
            continue
        counts = Counter()
        first_seen = {}
        best_rec = {}
        for rank, (key, r, w) in enumerate(cands):
            counts[key] += w
            if key not in first_seen:
                first_seen[key] = rank
                best_rec[key] = r
        winner = sorted(counts.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))[0][0]
        r = best_rec[winner]
        pred = r.get("prediction")
        score, reason, _ = score_fill_prediction(pred, row["accepted_per_blank"], row.get("subject"))
        pred_by_id[qid] = {
            "id": qid,
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": row["blank_count"],
            "prediction": pred,
            "raw_generation": r.get("raw_generation"),
            "score": score,
            "loss_reason": reason,
            "n_models": len(cands),
            "n_agree": int(counts[winner]),
        }

    correct = sum(1 for r in pred_by_id.values() if r["score"] == 1)
    valid = sum(1 for r in pred_by_id.values() if r["score"] is not None)
    bleu = bleu1_scores(rows, pred_by_id)
    result = {
        "label": args.label,
        "data_file": args.data_file,
        "pred_files": args.pred_files,
        "weights": weights,
        "expected": len(rows),
        "valid": valid,
        "correct": correct,
        "accuracy_valid": round(correct / valid, 6) if valid else None,
        "accuracy_expected": round(correct / len(rows), 6),
        "coverage": round(valid / len(rows), 6),
        "bleu1": bleu,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    write_json(Path(args.output), result)
    write_jsonl(Path(args.output).with_suffix(".pred.jsonl"), [pred_by_id[r["id"]] for r in rows])


if __name__ == "__main__":
    main()
