"""Score frozen test-prediction ablations once component test predictions exist.

Only reads the already-frozen test labels for reporting; model/weight selection
was done on the 46-question dev set before this script is run.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from common import PREDICTIONS, PROJECT, PROCESSED, RESULTS, read_jsonl

PY = sys.executable
SRC = PROJECT / "src"

SINGLES = {
    "fb_s7": PREDICTIONS / "fill_test_pred_fb_s7.jsonl",
    "fb_reg": PREDICTIONS / "fill_test_pred_fb_reg.jsonl",
    "plain": PREDICTIONS / "fill_test_pred_plain.jsonl",
    "synth": PREDICTIONS / "fill_test_pred_synth.jsonl",
    "plain_synth": PREDICTIONS / "fill_test_pred_plain_synth.jsonl",
}

# name -> (members in order, weights)
ENSEMBLES = {
    "ens_eq_s7_reg_plain_synth": (
        ["fb_s7", "fb_reg", "plain", "synth"], [1, 1, 1, 1]),
    "ens_w_s7_reg_plain_synth2": (
        ["fb_s7", "fb_reg", "plain", "synth"], [1, 1, 1, 2]),
    "ens_w_s7_reg_plain_synth2_plainsynth2": (
        ["fb_s7", "fb_reg", "plain", "synth", "plain_synth"], [1, 1, 1, 2, 2]),
    "ens_eq_5": (
        ["fb_s7", "fb_reg", "plain", "synth", "plain_synth"], [1, 1, 1, 1, 1]),
    "ens_w_base_s7_reg_plain_synth2": (
        ["base", "fb_s7", "fb_reg", "plain", "synth"], [1, 1, 1, 1, 2]),
}


def run(cmd: list[str]) -> None:
    print("[cmd]", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {proc.returncode}")


def pred_path(name: str) -> Path:
    if name == "base":
        return PROJECT.parent / "填空题一代模型及结果交付" / "predictions" / (
            "Predictions_mt5-base-zh-fill_run01.json"
        )
    return SINGLES[name]


def evaluate(pred: Path, out: Path) -> None:
    run([
        PY, str(SRC / "evaluate_fill_predictions.py"),
        "--split", "test",
        "--predictions", str(pred),
        "--output", str(out),
    ])


def main() -> None:
    # baseline single (from the first-generation delivery)
    base_pred = pred_path("base")
    if base_pred.exists():
        evaluate(base_pred, RESULTS / "test_abl_baseline.json")

    for name, path in SINGLES.items():
        if path.exists():
            evaluate(path, RESULTS / f"test_abl_{name}.json")

    for name, (members, weights) in ENSEMBLES.items():
        paths = [pred_path(m) for m in members]
        if not all(p.exists() for p in paths):
            print(f"[skip] {name}: missing {[str(p) for p in paths if not p.exists()]}")
            continue
        out_jsonl = PREDICTIONS / f"fill_test_abl_{name}.jsonl"
        run([
            PY, str(SRC / "predict_test_ensemble.py"),
            "--inputs", str(PROCESSED / "fill_test_inputs.jsonl"),
            "--pred-files", *[str(p) for p in paths],
            "--weights", *[str(w) for w in weights],
            "--output", str(out_jsonl),
        ])
        evaluate(out_jsonl, RESULTS / f"test_abl_{name}.json")

    summary = {}
    for p in sorted(RESULTS.glob("test_abl_*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        summary[p.stem[len("test_abl_"):]] = {
            "correct": doc.get("correct"),
            "expected": doc.get("expected"),
            "valid": doc.get("valid"),
            "coverage": doc.get("coverage"),
            "accuracy_valid": doc.get("accuracy_valid"),
            "accuracy_expected": doc.get("accuracy_expected"),
            "bleu1_macro": (doc.get("bleu1") or {}).get("macro"),
            "bleu1_strict_macro": (doc.get("bleu1") or {}).get("strict_macro"),
            "bleu1_corpus": (doc.get("bleu1") or {}).get("corpus"),
        }
    (RESULTS / "test_ablation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
