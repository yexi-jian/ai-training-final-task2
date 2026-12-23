"""Shared paths and small helpers for the fill-blank project."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
PROCESSED = PROJECT / "data" / "processed"
RESULTS = PROJECT / "results"
PREDICTIONS = PROJECT / "predictions"
MODELS = PROJECT / "models"
CONFIGS = PROJECT / "configs"
LOGS = PROJECT / "logs"


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def parse_model_output(text: str | None) -> tuple[list[Any] | None, str | None]:
    """Parse the JSON object required by the prompt.

    Returns (prediction_list, error_reason). A parse failure is reported as
    ``parse_error``; the caller decides how to score or record it.
    """
    if text is None:
        return None, "missing_prediction"
    raw = str(text).strip()
    if not raw:
        return None, "missing_prediction"

    # Tolerate code fences or explanatory text around the JSON object.
    start = raw.find("{")
    candidate = raw[start:] if start >= 0 else raw
    decoder = json.JSONDecoder()
    for source in (candidate, raw):
        try:
            value, _ = decoder.raw_decode(source)
        except Exception:
            continue
        if isinstance(value, dict):
            prediction = value.get("prediction")
            if isinstance(prediction, list):
                return prediction, None
        if isinstance(value, list):
            return value, None

    # Last-resort extraction for a model that omitted the outer object.
    match = re.search(
        r'"prediction"\s*:\s*(\[[\s\S]*?\])',
        raw,
        flags=re.IGNORECASE,
    )
    if match:
        try:
            value = json.loads(match.group(1))
            if isinstance(value, list):
                return value, None
        except Exception:
            pass
    return None, "parse_error"


def generation_limit(blank_count: int, base: int = 64) -> int:
    """A generous new-token budget based on the requested number of blanks."""
    return max(base, min(768, 24 * max(1, blank_count) + 32))
