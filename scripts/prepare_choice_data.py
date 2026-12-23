# -*- coding: utf-8 -*-
"""把原始选择题数据规范化为训练代码统一使用的 JSONL。"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.choice_data import load_choice_examples, save_choice_examples  # noqa: E402


def split_examples(examples, ratios, seed):
    items = list(examples)
    random.Random(seed).shuffle(items)
    n = len(items)
    n_train = int(n * ratios[0])
    n_dev = int(n * ratios[1])
    train = items[:n_train]
    dev = items[n_train:n_train + n_dev]
    test = items[n_train + n_dev:]
    return train, dev, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="原始 JSONL / JSON / CSV")
    ap.add_argument("--output", required=True, help="输出 JSONL；若加 --split，则作为输出目录")
    ap.add_argument("--field-map", default="", help="JSON 字符串，例如 '{\"question_field\":\"question\"}'")
    ap.add_argument("--split", action="store_true", help="按 8:1:1 分成 train/dev/test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    field_map = json.loads(args.field_map) if args.field_map else None
    examples = load_choice_examples(args.input, field_map)
    print(f"读取有效选择题：{len(examples)}")

    out = Path(args.output)
    if args.split:
        train, dev, test = split_examples(examples, (0.8, 0.1, 0.1), args.seed)
        out.mkdir(parents=True, exist_ok=True)
        save_choice_examples(train, out / "choice_train.jsonl")
        save_choice_examples(dev, out / "choice_dev.jsonl")
        save_choice_examples(test, out / "choice_test.jsonl")
        print(f"train={len(train)} dev={len(dev)} test={len(test)} -> {out}")
    else:
        save_choice_examples(examples, out)
        print(f"保存 {len(examples)} 条 -> {out}")


if __name__ == "__main__":
    main()
