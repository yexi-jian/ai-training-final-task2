"""Build synthetic multi-blank data (train augmentation + dev probe).

Idea: a multi-blank question can be approximated by composing several
single-blank questions into one prompt whose target array has the same
length as the number of composed questions. This teaches "array length ==
blank_count" without touching test data.

Only train rows are used for augmentation. Dev rows are composed only into a
separate synthetic dev probe used for validation, never into training.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from common import PROCESSED, read_jsonl, write_jsonl

PROJECT = Path(__file__).resolve().parents[1]


def extract_template() -> tuple[str, str]:
    """Return (prefix up to 题目：\\n, suffix from \\n\\n输出 JSON：) from a real prompt."""
    row = read_jsonl(PROCESSED / "fill_train.jsonl")[0]
    prompt = row["prompt"]
    m = re.search(r"(空位数：)(\d+)(。)", prompt)
    q = row["prompt"].split("题目：\n", 1)[1].rsplit("\n\n输出 JSON：", 1)[0]
    assert q in prompt
    prefix, suffix = prompt.split("题目：\n", 1)[0], "\n\n输出 JSON："
    return prefix, suffix


def make_prompt(prefix: str, suffix: str, questions: list[str], blank_count: int) -> str:
    k = blank_count
    prefix = re.sub(r"空位数：\d+。", f"空位数：{k}。", prefix, count=1)
    example = ",".join(f'"第{i}空答案"' for i in range(1, k + 1))
    prefix = re.sub(r"输出结构示例（数组长度以本题空位数为准）：\{.*?\}",
                    "输出结构示例（数组长度以本题空位数为准）：" + '{"prediction":[' + example + "]}",
                    prefix, count=1, flags=re.S)
    question_text = "\n".join(f"（{i}）{q}" for i, q in enumerate(questions, 1))
    return prefix + "题目：\n" + question_text + suffix


def make_row(rows: list[dict], prefix: str, suffix: str, qid: str) -> dict:
    k = len(rows)
    questions = [re.sub(r"\s+", " ", r["prompt"].split("题目：\n", 1)[1].rsplit("\n\n输出 JSON：", 1)[0]).strip()
                 for r in rows]
    answers = []
    accepted = []
    canonical = []
    for r in rows:
        assert int(r["blank_count"]) == 1
        tp = r["target_prediction"]
        assert isinstance(tp, list) and len(tp) == 1
        answers.append(tp[0])
        canonical.extend(r["canonical_prediction"])
        accepted.extend(r["accepted_per_blank"])
    prompt = make_prompt(prefix, suffix, questions, k)
    target = json.dumps({"prediction": answers}, ensure_ascii=False)
    return {
        "id": qid,
        "question_type": "fill_blank",
        "subject": rows[0].get("subject"),
        "school_stage": rows[0].get("school_stage"),
        "grade": rows[0].get("grade"),
        "blank_count": k,
        "prompt": prompt,
        "target": target,
        "target_prediction": answers,
        "canonical_prediction": canonical,
        "accepted_per_blank": accepted,
        "synthetic": True,
        "source_ids": [r["id"] for r in rows],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    prefix, suffix = extract_template()

    train = read_jsonl(PROCESSED / "fill_train.jsonl")
    dev = read_jsonl(PROCESSED / "fill_dev.jsonl")
    singles = [r for r in train if int(r["blank_count"]) == 1]
    multis = [r for r in train if int(r["blank_count"]) != 1]
    print("train singles", len(singles), "multis", len(multis))

    synth_rows = list(train)  # keep originals
    used = 0
    # deterministic compositions: for each k, pair/group singles into disjoint groups
    for k, per_group_repeats in [(2, 3), (3, 2), (5, 1)]:
        order = list(range(len(singles)))
        for rep in range(per_group_repeats):
            rng.shuffle(order)
            for i in range(0, len(order) - k + 1, k):
                group = [singles[order[i + j]] for j in range(k)]
                row = make_row(group, prefix, suffix, f"synth{k}_{used:04d}")
                synth_rows.append(row)
                used += 1
    rng.shuffle(synth_rows)
    out_train = PROJECT / "data" / "synth" / "fill_train_synth.jsonl"
    write_jsonl(out_train, synth_rows)
    print("train synth total", len(synth_rows), "synthetic", used)

    # dev probe: disjoint groups of dev questions, all k=2, 3, 5
    dev_synth = []
    idx = 0
    dev_singles = [r for r in dev if int(r["blank_count"]) == 1]
    order = list(range(len(dev_singles)))
    rng.shuffle(order)
    for k in (2, 3, 5):
        for i in range(0, len(order) - k + 1, k):
            group = [dev_singles[order[i + j]] for j in range(k)]
            # dev rows have no "target"/"target_prediction"; add from canonical
            for r in group:
                r.setdefault("target_prediction", list(r["canonical_prediction"]))
            dev_synth.append(make_row(group, prefix, suffix, f"devsynth{k}_{idx:04d}"))
            idx += 1
    out_dev = PROJECT / "data" / "synth" / "fill_dev_synth.jsonl"
    write_jsonl(out_dev, dev_synth)
    print("dev synth total", len(dev_synth), "by k", {k: sum(1 for r in dev_synth if r["blank_count"] == k) for k in (2, 3, 5)})


if __name__ == "__main__":
    main()
