"""Collect dev/synth-dev results into markdown comparison tables."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def f(v, digits=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main():
    names = sorted(p.stem.replace("dev_", "") for p in RESULTS.glob("dev_*.json"))
    rows = []
    for n in names:
        if n.startswith("_tmp") or n.startswith("synthdev_"):
            continue
        d = load(RESULTS / f"dev_{n}.json") or {}
        s = load(RESULTS / f"dev_synthdev_{n}.json") or {}
        rows.append((n, d, s))
    print("## Dev (46 single-blank math)\n")
    print("| run | valid | correct | EM(expected) | BLEU1 macro | strict |")
    print("|---|---|---|---|---|---|")
    for n, d, s in rows:
        b = d.get("bleu1") or {}
        print(f"| {n} | {d.get('valid')} | {d.get('correct')} | {f(d.get('accuracy_expected'))} | {f(b.get('macro'))} | {f(b.get('strict_macro'))} |")
    print("\n## Synth-dev (47 constructed multi-blank, proxy)\n")
    print("| run | valid | correct | EM(expected) | BLEU1 macro |")
    print("|---|---|---|---|---|")
    for n, d, s in rows:
        b = s.get("bleu1") or {}
        print(f"| {n} | {s.get('valid')} | {s.get('correct')} | {f(s.get('accuracy_expected'))} | {f(b.get('macro'))} |")


if __name__ == "__main__":
    main()
