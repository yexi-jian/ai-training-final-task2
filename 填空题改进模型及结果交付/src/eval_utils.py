"""Generation + parsing helpers shared by dev evaluation and test prediction."""

from __future__ import annotations

from typing import Any

import torch

from common import generation_limit, parse_model_output


def generate_and_parse(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    device: str,
    *,
    max_input_len: int = 1024,
    batch_size: int = 8,
    num_beams: int = 4,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    repetition_penalty: float = 1.0,
    max_new_tokens: int | None = None,
) -> list[tuple[list[Any] | None, str, str | None]]:
    """Return [(prediction, raw_text, err)] in the same order as rows."""
    out: list[tuple[list[Any] | None, str, str | None]] = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        enc = tokenizer(
            [r["prompt"] for r in chunk],
            max_length=max_input_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        limit = max_new_tokens or generation_limit(max(int(r.get("blank_count") or 1) for r in chunk))
        gen_kwargs = dict(
            max_new_tokens=limit,
            num_beams=num_beams,
            early_stopping=True,
        )
        if length_penalty != 1.0:
            gen_kwargs["length_penalty"] = length_penalty
        if no_repeat_ngram_size:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
        if repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        with torch.inference_mode():
            ids = model.generate(**enc, **gen_kwargs)
        texts = tokenizer.batch_decode(ids, skip_special_tokens=True)
        for text in texts:
            pred, err = parse_model_output(text)
            out.append((pred, text, err))
    return out
