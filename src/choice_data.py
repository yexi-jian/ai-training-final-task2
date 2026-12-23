# -*- coding: utf-8 -*-
"""选择题数据读取与标准化。

支持 JSONL / JSON / CSV。兼容：
- 标准单选：{"id","question","options":[...],"answer":"A"}
- 文字题库单选：{"stem"/"question","choices":{...},"answers":["A"]}
- 多选：{"questions"/"question","choices":{...},"answers":["A","C"]}
- 选项数可变（3/4/5）；多选标签为 multi-hot。
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

IMG_RE = re.compile(r"\{\{IMG:\d+\}\}")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = IMG_RE.sub("[图片]", text)
    return re.sub(r"\s+", " ", text).strip()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            return list(csv.DictReader(fh))
    text = path.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "records", "items", "examples"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"无法识别数据格式：{path}")


def _ordered_options(raw: Any) -> list[str]:
    if isinstance(raw, dict):
        keys = list(raw.keys())
        if all(str(k).upper() in LETTERS for k in keys):
            keys = sorted(keys, key=lambda k: LETTERS.index(str(k).upper()))
        return [clean_text(raw[k]) for k in keys]
    if isinstance(raw, (list, tuple)):
        return [clean_text(x) for x in raw]
    raise ValueError(f"options 必须是 list 或 dict，实际是 {type(raw).__name__}")


def _parse_one(value: Any, options: list[str]) -> int:
    if isinstance(value, bool):
        raise ValueError(f"答案不能是布尔值：{value!r}")
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        idx = int(value)
    elif isinstance(value, str) and len(value.strip()) == 1 and value.strip().upper() in LETTERS:
        idx = LETTERS.index(value.strip().upper())
    elif value in options:
        idx = options.index(value)
    else:
        raise ValueError(f"无法解析答案 {value!r}")
    if not 0 <= idx < len(options):
        raise ValueError(f"答案索引越界 {idx}/{len(options)}")
    return idx


def normalize_record(row: dict[str, Any], field_map: dict[str, str] | None = None) -> dict[str, Any] | None:
    """把一条原始记录转统一结构；非选择题返回 None。"""
    cfg = field_map or {}
    qtype = row.get(cfg.get("type_field", "question_type"))
    if qtype is not None and str(qtype).lower() not in {"choice", "single_choice", "multiple_choice", "mcq", "选择题"}:
        return None

    id_field = cfg.get("id_field", "id")
    q_field = cfg.get("question_field", "stem")
    o_field = cfg.get("options_field", "options")
    a_field = cfg.get("answer_field", "answer")
    if id_field not in row:
        for k in ("id", "qid", "question_id"):
            if k in row:
                id_field = k
                break
    if q_field not in row:
        for k in ("question", "stem", "text"):
            if k in row:
                q_field = k
                break
    if o_field not in row:
        for k in ("choices", "options"):
            if k in row:
                o_field = k
                break

    options = _ordered_options(row.get(o_field))
    if len(options) < 2 or any(not o for o in options):
        raise ValueError(f"{row.get(id_field)}: options 数量不足或为空")

    if "answer_indices" in row and isinstance(row["answer_indices"], list):
        idxs = sorted({_parse_one(v, options) for v in row["answer_indices"]})
    else:
        raw = row.get(a_field)
        if raw is None:
            for k in ("answers", "label", "answer_index"):
                if k in row:
                    raw = row[k]
                    break
        if raw is None:
            raise ValueError(f"{row.get(id_field)}: 缺少答案")
        if isinstance(raw, list) and len(raw) and all(isinstance(x, (int, float)) for x in raw) and set(map(float, raw)) <= {0.0, 1.0}:
            # multi-hot label
            idxs = [i for i, v in enumerate(raw) if float(v) >= 0.5]
        elif isinstance(raw, list):
            idxs = sorted({_parse_one(v, options) for v in raw})
        else:
            idxs = [_parse_one(raw, options)]

    if not idxs:
        raise ValueError(f"{row.get(id_field)}: 空答案")
    is_multi = str(qtype or "").lower() == "multiple_choice" or len(idxs) > 1
    out: dict[str, Any] = {
        "id": str(row.get(id_field, "")),
        "question": clean_text(row.get(q_field, "")),
        "options": options,
        "answer": [LETTERS[i] for i in idxs],
        "answer_indices": idxs,
        "question_type": str(qtype) if qtype is not None else ("multiple_choice" if is_multi else "single_choice"),
    }
    if not is_multi:
        out["answer"] = LETTERS[idxs[0]]
        out["answer_index"] = idxs[0]
    else:
        out["label"] = [1 if i in idxs else 0 for i in range(len(options))]
    for key in ("school_stage", "grade", "subject", "answers", "label"):
        if key in row:
            out[key] = row[key]
    out["answers"] = [LETTERS[i] for i in idxs]
    return out


def load_choice_examples(
    path: Path | str,
    field_map: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    rows = _load_rows(Path(path))
    out: list[dict[str, Any]] = []
    for row in rows:
        item = normalize_record(row, field_map)
        if item is not None:
            out.append(item)
    if not out:
        raise ValueError(f"没有读到选择题：{path}")
    return out


def save_choice_examples(examples: Iterable[dict[str, Any]], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for item in examples:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
