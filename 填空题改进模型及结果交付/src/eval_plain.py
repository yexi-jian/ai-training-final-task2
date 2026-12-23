"""Evaluate a plain-answer checkpoint on a dev-style file (with labels)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import PROCESSED, PROJECT, read_jsonl, write_json, write_jsonl
from eval_plain_base import run_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-file", default=str(PROJECT / "data" / "plain" / "fill_dev_plain.jsonl"))
    ap.add_argument("--repair-length", action="store_true")
    ap.add_argument("--max-input-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    ap.add_argument("--no-repeat-ngram-size", type=int, default=0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=0)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--label", type=str, default="")
    args = ap.parse_args()

    result, pred_rows = run_eval(
        args.model_dir, args.data_file,
        repair_length=args.repair_length,
        max_input_len=args.max_input_len,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
        max_new_tokens=args.max_new_tokens or None,
        label=args.label,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.output:
        out = Path(args.output)
        write_json(out, result)
        write_jsonl(out.with_name(out.name.replace(".json", ".pred.jsonl")), pred_rows)


if __name__ == "__main__":
    main()
