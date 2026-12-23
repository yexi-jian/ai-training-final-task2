"""Print markdown comparison tables for the fill-blank experiments."""

from __future__ import annotations

import json
from pathlib import Path

from common import RESULTS


def load(name: str) -> dict | None:
    p = RESULTS / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "-"


def row(name: str, label: str, d: dict) -> str:
    return "| {} | {} | {} | {} | {} | {} | {} |".format(
        label,
        f"{d.get('correct', '-')}/{d.get('expected', '-')}",
        fmt(d.get("accuracy_valid")),
        fmt(d.get("accuracy_expected")),
        fmt((d.get("bleu1") or {}).get("macro")),
        fmt(d.get("coverage")),
        d.get("seconds", "-"),
    )


def main() -> None:
    header = "| 模型/配置 | 正确/总数 | EM(valid) | EM(expected) | BLEU1(macro) | 覆盖率 | 秒 |"
    sep = "|---|---|---|---|---|---|---|"
    dev_files = [
        ("dev_baseline.json", "baseline (mt5, 原交付)"),
        ("dev_frombase_orig.json", "F1: 从头复现 lr5e-5"),
        ("dev_fb_s7.json", "fb_s7 (seed 7)"),
        ("dev_fb_s123.json", "fb_s123 (seed 123)"),
        ("dev_fb_reg.json", "fb_reg (labelsmooth 0.1)"),
        ("dev_synth.json", "synth (JSON prompt + 多空合成)"),
        ("dev_plain.json", "plain (纯文本答案 prompt)"),
        ("dev_plain_synth.json", "plain_synth (plain + 多空合成)"),
        ("dev_soup_f1_s7.json", "soup f1+s7"),
        ("dev_soup_f1_s7_s123.json", "soup f1+s7+s123"),
        ("dev_soup_f1_s7_reg.json", "soup f1+s7+reg"),
        ("dev_soup_all4.json", "soup all4"),
        ("dev_ens_f1_s7.json", "vote f1+s7"),
        ("dev_ens_f1_s7_s123.json", "vote f1+s7+s123"),
        ("dev_ens_all4.json", "vote all4"),
        ("dev_ens_all4_plus_base.json", "vote all4+base"),
        ("dev_ens_eq_s7_reg_plain_synth.json", "vote eq s7+reg+plain+synth"),
        ("dev_ens_w_s7_reg_plain_synth2.json", "vote W s7+reg+plain+synthx2"),
        ("dev_ens_w_base_s7_plain_synth2.json", "vote W base+s7+plain+synthx2"),
        ("dev_ens_w_f1_s7reg_synth.json", "vote W f1+s7x2+regx2+synth"),
    ]
    print("### dev (46 题)")
    print(header)
    print(sep)
    for fname, label in dev_files:
        d = load(fname)
        if d is None:
            continue
        print(row(fname, label, d))
    print()
    print("### dev_synth (47 题，多空合成验证集)")
    print(header)
    print(sep)
    for fname, label in sorted(
        (p.name, p.stem)
        for p in (RESULTS).glob("dev_synthdev_*.json")
    ):
        d = load(fname)
        print(row(fname, label, d))


if __name__ == "__main__":
    main()
