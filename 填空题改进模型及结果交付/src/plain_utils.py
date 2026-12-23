"""Generation/parsing helpers for the plain-answer prompt variant."""

from __future__ import annotations

import re
from typing import Any

import torch

from common import generation_limit

ANSWER_PREFIX_RE = re.compile(r"^\s*答案[：:]\s*")


def parse_plain_output(text: str, blank_count: int, repair_length: bool = False):
    """Return (prediction_list | None, error)."""
    t = ANSWER_PREFIX_RE.sub("", str(text or "")).strip()
    if not t:
        return None, "parse_error"
    if blank_count <= 1:
        # Keep the generated string as the single answer.
        return [t], None
    segs = [s.strip() for s in t.split("|||")]
    if repair_length:
        if len(segs) < blank_count:
            fill = segs[-1] if segs else ""
            segs = segs + [fill] * (blank_count - len(segs))
        else:
            segs = segs[:blank_count]
        return segs, None
    if len(segs) != blank_count:
        return None, "invalid_format"
    return segs, None


def generate_plain(
    model,
    tokenizer,
    rows: list[dict[str, Any]],
    device: str,
    *,
    max_input_len: int = 1024,
    batch_size: int = 8,
    num_beams: int = 4,
    max_new_tokens: int | None = None,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
) -> list[tuple[Any, str, str | None]]:
    results: list[tuple[Any, str, str | None]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        enc = tokenizer(
            [r["prompt"] for r in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_len,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        limit = max_new_tokens or generation_limit(
            max(int(r["blank_count"]) for r in chunk)
        )
        with torch.inference_mode():
            ids = model.generate(
                **enc,
                max_new_tokens=limit,
                num_beams=num_beams,
                early_stopping=True,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                repetition_penalty=repetition_penalty,
            )
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for row, text in zip(chunk, texts):
            pred, err = parse_plain_output(text, int(row["blank_count"]))
            results.append((pred, text, err))
    return results
