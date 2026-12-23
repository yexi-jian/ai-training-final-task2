"""Prepare the fill-blank train/dev/test files from the official mT5 data.

The script intentionally keeps test labels out of the fill-test input file.
Test labels are written separately and used only by the evaluation code.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
RAW_DIR = WORKSPACE / "测试版"
MT5_DIR = WORKSPACE / "mT5微调数据"
OUT_DIR = PROJECT / "data" / "processed"


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def raw_context(raw_row: dict[str, Any]) -> str:
    """Question text plus choices for unsupervised domain adaptation."""
    text = str(raw_row.get("question", "")).strip()
    choices = raw_row.get("choices") or {}
    if isinstance(choices, dict) and choices:
        lines = [text, ""]
        for label in sorted(choices):
            value = str(choices[label]).strip()
            if value:
                lines.append(f"{label}. {value}")
        text = "\n".join(lines).strip()
    return text


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    deferred = read_json(MT5_DIR / "复核清单.json")
    deferred_by_split = collections.Counter(x["split"] for x in deferred)

    summary: dict[str, Any] = {
        "source": {
            "raw_dir": str(RAW_DIR),
            "mt5_dir": str(MT5_DIR),
        },
        "deferred_review": {
            "total": len(deferred),
            "by_split": dict(deferred_by_split),
            "by_question_type": dict(collections.Counter(x["question_type"] for x in deferred)),
        },
        "splits": {},
    }

    official_test_meta: list[dict[str, Any]] = []

    for split in ("train", "dev", "test"):
        raw_rows = read_json(RAW_DIR / f"{split}.json")
        mt5_rows = read_json(MT5_DIR / f"{split}.json")
        key_rows = read_json(MT5_DIR / "评分键" / f"{split}.json")

        raw_by_id = {row["id"]: row for row in raw_rows}
        key_by_id = {row["id"]: row for row in key_rows}
        mt5_ids = {row["id"] for row in mt5_rows}
        raw_ids = set(raw_by_id)

        if len(mt5_rows) != len(mt5_ids):
            raise ValueError(f"{split}: duplicate ids in mT5 data")
        if mt5_ids - raw_ids:
            raise ValueError(f"{split}: mT5 ids missing from raw split")
        if len(key_by_id) != len(mt5_rows):
            raise ValueError(f"{split}: key count mismatch ({len(key_by_id)} vs {len(mt5_rows)})")

        fill_rows: list[dict[str, Any]] = []
        fill_labels: list[dict[str, Any]] = []
        all_types = collections.Counter(row["question_type"] for row in mt5_rows)
        subject_counter: collections.Counter[str] = collections.Counter()
        stage_counter: collections.Counter[str] = collections.Counter()
        blank_counter: collections.Counter[int] = collections.Counter()
        target_lengths: list[int] = []
        prompt_lengths: list[int] = []

        for row in mt5_rows:
            qid = row["id"]
            qtype = row["question_type"]
            raw_row = raw_by_id[qid]
            key_row = key_by_id[qid]
            if qtype != "fill_blank":
                continue

            prompt = row["prompt"]
            blank_count = int(row.get("blank_count") or 0)
            accepted = key_row.get("accepted_per_blank") or []
            canonical = key_row.get("canonical_prediction") or []
            if blank_count != len(accepted):
                raise ValueError(f"{split}/{qid}: blank_count != accepted_per_blank length")
            if blank_count != len(canonical):
                raise ValueError(f"{split}/{qid}: blank_count != canonical_prediction length")

            subject_counter[raw_row.get("subject", "")] += 1
            stage_counter[raw_row.get("school_stage", "")] += 1
            blank_counter[blank_count] += 1
            prompt_lengths.append(len(prompt))

            base_row: dict[str, Any] = {
                "id": qid,
                "question_type": qtype,
                "subject": raw_row.get("subject"),
                "school_stage": raw_row.get("school_stage"),
                "grade": raw_row.get("grade"),
                "blank_count": blank_count,
                "prompt": prompt,
            }

            if split == "test":
                fill_labels.append(
                    {
                        "id": qid,
                        "question_type": qtype,
                        "blank_count": blank_count,
                        "canonical_prediction": canonical,
                        "accepted_per_blank": accepted,
                    }
                )
                fill_rows.append(base_row)
            else:
                target = row.get("target")
                if not target:
                    raise ValueError(f"{split}/{qid}: missing target")
                parsed = json.loads(target)
                target_prediction = parsed.get("prediction")
                if not isinstance(target_prediction, list):
                    raise ValueError(f"{split}/{qid}: target.prediction is not a list")
                if len(target_prediction) != blank_count:
                    raise ValueError(f"{split}/{qid}: target prediction length mismatch")
                target_lengths.extend(len(str(x)) for x in target_prediction)
                base_row.update(
                    {
                        "target": target,
                        "target_prediction": target_prediction,
                        "canonical_prediction": canonical,
                        "accepted_per_blank": accepted,
                    }
                )
                fill_rows.append(base_row)

        if split == "train":
            write_jsonl(OUT_DIR / "fill_train.jsonl", fill_rows)
        elif split == "dev":
            write_jsonl(OUT_DIR / "fill_dev.jsonl", fill_rows)
        else:
            write_jsonl(OUT_DIR / "fill_test_inputs.jsonl", fill_rows)
            write_jsonl(OUT_DIR / "fill_test_labels.jsonl", fill_labels)

        summary["splits"][split] = {
            "raw_question_types": dict(collections.Counter(row["question_type"] for row in raw_rows)),
            "usable_question_types": dict(all_types),
            "usable_total": len(mt5_rows),
            "usable_fill": len(fill_rows),
            "deferred": deferred_by_split[split],
            "fill_by_subject": dict(subject_counter),
            "fill_by_stage": dict(stage_counter),
            "fill_by_blank_count": {str(k): v for k, v in sorted(blank_counter.items())},
            "fill_prompt_chars": {
                "min": min(prompt_lengths) if prompt_lengths else None,
                "max": max(prompt_lengths) if prompt_lengths else None,
                "mean": round(sum(prompt_lengths) / len(prompt_lengths), 2) if prompt_lengths else None,
            },
            "fill_answer_chars": {
                "min": min(target_lengths) if target_lengths else None,
                "max": max(target_lengths) if target_lengths else None,
                "mean": round(sum(target_lengths) / len(target_lengths), 2) if target_lengths else None,
            },
        }

        if split == "test":
            for row in mt5_rows:
                raw_row = raw_by_id[row["id"]]
                official_test_meta.append(
                    {
                        "id": row["id"],
                        "question_type": row["question_type"],
                        "subject": raw_row.get("subject"),
                        "school_stage": raw_row.get("school_stage"),
                    }
                )

    write_jsonl(OUT_DIR / "official_test_meta.jsonl", official_test_meta)

    # Domain-adaptive pretraining corpus: only train questions + choices, no answers.
    train_raw = read_json(RAW_DIR / "train.json")
    train_mt5 = read_json(MT5_DIR / "train.json")
    train_mt5_ids = {row["id"] for row in train_mt5}
    dapt_rows = []
    for raw_row in train_raw:
        qid = raw_row["id"]
        if qid not in train_mt5_ids:
            continue
        text = raw_context(raw_row)
        if text:
            dapt_rows.append({"id": qid, "text": text})
    if len(dapt_rows) != 9999:
        raise ValueError(f"expected 9999 DAPT texts, got {len(dapt_rows)}")
    write_jsonl(OUT_DIR / "dapt_corpus.jsonl", dapt_rows)

    summary["dapt_corpus"] = {"rows": len(dapt_rows), "split": "train only"}
    summary["official_test"] = {
        "total": len(official_test_meta),
        "ids": len({row["id"] for row in official_test_meta}),
        "question_types": dict(collections.Counter(row["question_type"] for row in official_test_meta)),
    }
    with (OUT_DIR / "stats.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
