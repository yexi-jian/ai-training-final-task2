"""Build plain-answer prompt/target files for an ablation variant.

Variant motivation: the baseline prompt/target spends most target tokens on
JSON boilerplate. This variant keeps the same questions but asks the model to
output only the answer(s), separated by "|||" for multi-blank items.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from common import PROCESSED, PROJECT, read_jsonl, write_jsonl

OUT = PROJECT / "data" / "plain"
PROMPT_RE = re.compile(r"题目：\n(.*?)\n\n输出 JSON：\s*$", re.S)


def extract_question(prompt: str) -> str:
    m = PROMPT_RE.search(prompt)
    if not m:
        raise ValueError("cannot extract question from prompt")
    return m.group(1)


def make_prompt(question: str, blank_count: int) -> str:
    if blank_count == 1:
        return (
            "你正在完成一道填空题。\n\n"
            "请直接写出该空的答案，只输出答案本身，不要解释：\n\n"
            f"题目：\n{question}\n\n答案："
        )
    return (
        "你正在完成一道填空题。\n\n"
        f"本题有{blank_count}个空。请按题面顺序写出每个空的答案，"
        "并用“|||”分隔，只输出答案本身，不要解释：\n\n"
        f"题目：\n{question}\n\n答案："
    )


def convert_row(row: dict) -> dict:
    question = extract_question(row["prompt"])
    out = {
        "id": row["id"],
        "question_type": row["question_type"],
        "subject": row.get("subject"),
        "school_stage": row.get("school_stage"),
        "grade": row.get("grade"),
        "blank_count": int(row["blank_count"]),
        "prompt": make_prompt(question, int(row["blank_count"])),
    }
    if "target" in row:
        canonical = row.get("canonical_prediction") or row.get("target_prediction")
        out["target"] = "|||".join(str(a) for a in canonical)
        out["canonical_prediction"] = canonical
        out["accepted_per_blank"] = row.get("accepted_per_blank")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for src_name, dst_name in (
        ("fill_train.jsonl", "fill_train_plain.jsonl"),
        ("fill_dev.jsonl", "fill_dev_plain.jsonl"),
        ("fill_test_inputs.jsonl", "fill_test_inputs_plain.jsonl"),
    ):
        rows = [convert_row(r) for r in read_jsonl(PROCESSED / src_name)]
        write_jsonl(OUT / dst_name, rows)
        print(src_name, "->", dst_name, len(rows))


if __name__ == "__main__":
    main()
