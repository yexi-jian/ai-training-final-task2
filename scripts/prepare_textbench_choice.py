# -*- coding: utf-8 -*-
"""把 shixunceshi/测试版 的文字题库转成选择题训练 JSONL。

输出（默认 data/choice）：
    single_train.jsonl / single_dev.jsonl / single_test.jsonl
    multi_train.jsonl  / multi_dev.jsonl  / multi_test.jsonl
    all_train.jsonl    / all_dev.jsonl    / all_test.jsonl

说明：
- 仅使用 mT5微调数据/{split}.json 中实际可用的 ID（去掉复核暂缓题）。
- 用 测试版 的原始结构化字段 question / choices / answers 作监督，不用测试版 test 的答案喂模型。
- 单选的选项数可能是 3/4/5；多选固定 4 个，标签是 multi-hot。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.choice_data import clean_text  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def ordered_choices(raw: dict[str, Any]) -> list[str]:
    keys = list(raw.keys())
    keys.sort(key=lambda k: LETTERS.index(str(k).upper()) if str(k).upper() in LETTERS else 99)
    return [clean_text(raw[k]) for k in keys], keys


def convert(row: dict[str, Any], qtype: str) -> dict[str, Any]:
    question = clean_text(row.get("question", ""))
    choices, keys = ordered_choices(row.get("choices", {}))
    if qtype == "single_choice":
        answers = [str(a).strip().upper() for a in row.get("answers", [])]
        if len(answers) != 1 or answers[0] not in keys:
            raise ValueError(f"{row.get('id')}: 单选答案异常 {row.get('answers')}")
        idx = keys.index(answers[0])
        item = {
            "id": row["id"], "question": question, "options": choices,
            "answer": answers[0], "answer_index": idx,
            "question_type": qtype,
            "school_stage": row.get("school_stage"), "grade": row.get("grade"),
            "subject": row.get("subject"),
        }
    else:
        answers = sorted({str(a).strip().upper() for a in row.get("answers", [])})
        if len(answers) < 2 or any(a not in keys for a in answers):
            raise ValueError(f"{row.get('id')}: 多选答案异常 {row.get('answers')}")
        idxs = sorted(keys.index(a) for a in answers)
        label = [1 if i in idxs else 0 for i in range(len(choices))]
        item = {
            "id": row["id"], "question": question, "options": choices,
            "answer": answers, "answers": answers, "answer_indices": idxs, "label": label,
            "question_type": qtype,
            "school_stage": row.get("school_stage"), "grade": row.get("grade"),
            "subject": row.get("subject"),
        }
    return item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "shixunceshi"))
    ap.add_argument("--out", default=str(ROOT / "data" / "choice"))
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for split in ("train", "dev", "test"):
        raw_path = root / "测试版" / f"{split}.json"
        valid_path = root / "mT5微调数据" / f"{split}.json"
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        valid_ids = {x["id"] for x in json.loads(valid_path.read_text(encoding="utf-8"))}
        single, multi, all_rows = [], [], []
        for row in raw:
            if row.get("id") not in valid_ids:
                continue
            qtype = row.get("question_type")
            if qtype not in ("single_choice", "multiple_choice"):
                continue
            item = convert(row, qtype)
            all_rows.append(item)
            (single if qtype == "single_choice" else multi).append(item)
        for name, rows in [("single", single), ("multi", multi), ("all", all_rows)]:
            p = out / f"{name}_{split}.jsonl"
            with open(p, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{split}: single={len(single)} multi={len(multi)} all={len(all_rows)} -> {out}")


if __name__ == "__main__":
    main()
