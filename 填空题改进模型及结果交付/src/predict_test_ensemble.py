"""Majority-vote ensemble over several fill-blank test prediction files."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from common import read_jsonl, write_json, write_jsonl


def load_rows(path: Path) -> dict[str, dict]:
    out = {}
    if path.suffix.lower() == ".jsonl":
        rows = read_jsonl(path)
    else:
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc["predictions"] if isinstance(doc, dict) else doc
    for r in rows:
        out[r["id"]] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="jsonl of fill_test_inputs (for order/metadata)")
    ap.add_argument("--pred-files", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    rows = read_jsonl(Path(args.inputs))
    files = [load_rows(Path(p)) for p in args.pred_files]
    weights = args.weights or [1.0] * len(files)
    assert len(weights) == len(files), "weights must match pred-files"
    records = []
    for row in rows:
        qid = row["id"]
        cands = []
        for rank, (d, w) in enumerate(zip(files, weights)):
            r = d.get(qid)
            if r is None:
                continue
            cands.append((json.dumps(r.get("prediction"), ensure_ascii=False, sort_keys=True), r, rank, w))
        if not cands:
            records.append({"id": qid, "prediction": None, "n_models": 0, "n_agree": 0})
            continue
        counts = collections.Counter()
        first_seen = {}
        rec_by_key = {}
        for key, r, rank, w in cands:
            counts[key] += w
            if key not in first_seen:
                first_seen[key] = rank
                rec_by_key[key] = r
        winner = sorted(counts.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))[0][0]
        r = rec_by_key[winner]
        records.append({
            "id": qid,
            "question_type": row["question_type"],
            "subject": row.get("subject"),
            "school_stage": row.get("school_stage"),
            "blank_count": int(row["blank_count"]),
            "prediction": r.get("prediction"),
            "n_models": len(cands),
            "n_agree": round(float(counts[winner]), 4),
        })
    write_jsonl(Path(args.output), records)
    meta = {
        "pred_files": args.pred_files,
        "weights": weights,
        "n": len(records),
        "valid": sum(1 for r in records if r["prediction"] is not None),
        "output": args.output,
    }
    write_json(Path(args.output).with_suffix(".meta.json"), meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
