"""Final improved-model test pipeline: per-model inference -> weighted ensemble -> score.

Run after the candidate models are frozen and the dev choice is made.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import PREDICTIONS, PROCESSED, PROJECT, RESULTS, read_jsonl, write_json

PY = sys.executable
SRC = PROJECT / "src"

MODELS = {
    "fb_s7": {
        "kind": "json",
        "run_id": "fb_s7",
        "model_id": "mt5-base-zh-fill-fb-s7",
        "model_dir": str(PROJECT / "runs" / "fb_s7"),
    },
    "fb_reg": {
        "kind": "json",
        "run_id": "fb_reg",
        "model_id": "mt5-base-zh-fill-fb-reg",
        "model_dir": str(PROJECT / "runs" / "fb_reg"),
    },
    "synth": {
        "kind": "json",
        "run_id": "synth_lr5e5_s42",
        "model_id": "mt5-base-zh-fill-synth",
        "model_dir": str(PROJECT / "runs" / "synth_lr5e5_s42"),
    },
    "plain": {
        "kind": "plain",
        "run_id": "plain",
        "model_id": "mt5-base-zh-fill-plain",
        "model_dir": str(PROJECT / "runs" / "plain_lr5e5_s42"),
    },
    "plain_synth": {
        "kind": "plain",
        "run_id": "plain_synth",
        "model_id": "mt5-base-zh-fill-plain-synth",
        "model_dir": str(PROJECT / "runs" / "plain_synth_lr5e5_s42"),
    },
    "base": {
        "kind": "json",
        "run_id": "base",
        "model_id": "mt5-base-zh-fill-base",
        "model_dir": str(PROJECT.parent / "填空题一代模型及结果交付" / "models" / "fill_baseline"),
    },
}


def run(cmd: list[str]) -> None:
    print("[cmd]", " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit(f"command failed with exit code {proc.returncode}")


def parse_weights(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name, value = part.split("=", 1)
        out[name.strip()] = float(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--weights",
        default="fb_s7=1,fb_reg=1,plain=1,synth=2",
        help="weighted-ensemble members, e.g. fb_s7=1,fb_reg=1,plain=1,synth=2",
    )
    ap.add_argument("--reuse", action="store_true", help="reuse existing per-model prediction jsonl files")
    args = ap.parse_args()

    t0 = time.time()
    weights = {k: v for k, v in parse_weights(args.weights).items() if v > 0}
    if not weights:
        raise SystemExit("no positive weights given")
    for name in weights:
        if name not in MODELS:
            raise SystemExit(f"unknown model {name}; known: {sorted(MODELS)}")
        if not Path(MODELS[name]["model_dir"]).is_dir():
            raise SystemExit(f"model dir missing for {name}: {MODELS[name]['model_dir']}")

    config_dir = PROJECT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    pred_files: list[str] = []
    member_meta = []
    for name in weights:
        info = MODELS[name]
        cfg_path = config_dir / f"final_{name}.json"
        write_json(
            cfg_path,
            {
                "model_id": info["model_id"],
                "model_version": "v1",
                "run_id": info["run_id"],
                "model_dir": info["model_dir"],
            },
        )
        pred_jsonl = PREDICTIONS / f"fill_test_pred_{name}.jsonl"
        if not (args.reuse and pred_jsonl.exists()):
            if info["kind"] == "json":
                official_path = PREDICTIONS / f"Predictions_{info['model_id']}_{info['run_id']}.json"
                run([
                    PY, str(SRC / "predict_fill_test.py"),
                    "--config", str(cfg_path),
                    "--model-dir", info["model_dir"],
                    "--output", str(official_path),
                    "--pred-jsonl", str(pred_jsonl),
                    "--meta-out", str(RESULTS / f"fill_test_meta_{name}.json"),
                    "--max-input-len", "1024",
                    "--batch-size", "4",
                    "--num-beams", "4",
                ])
            else:
                run([
                    PY, str(SRC / "predict_plain_test.py"),
                    "--config", str(cfg_path),
                    "--model-dir", info["model_dir"],
                    "--pred-jsonl", str(pred_jsonl),
                    "--max-input-len", "1024",
                    "--batch-size", "4",
                    "--num-beams", "4",
                ])
        else:
            print(f"[reuse] {pred_jsonl}", flush=True)
        rows = read_jsonl(pred_jsonl)
        if len(rows) != 262:
            raise SystemExit(f"{name}: expected 262 test rows, got {len(rows)}")
        pred_files.append(str(pred_jsonl))
        member_meta.append({
            "name": name,
            "kind": info["kind"],
            "weight": weights[name],
            "run_id": info["run_id"],
            "model_dir": info["model_dir"],
            "pred_jsonl": str(pred_jsonl),
        })

    ensemble_jsonl = PREDICTIONS / "fill_test_ensemble_predictions.jsonl"
    run([
        PY, str(SRC / "predict_test_ensemble.py"),
        "--inputs", str(PROCESSED / "fill_test_inputs.jsonl"),
        "--pred-files", *pred_files,
        "--weights", *[str(weights[n]) for n in weights],
        "--output", str(ensemble_jsonl),
    ])

    final_cfg = {
        "prompt_version": "fill_mt5_prompt_v1 + plain-answer variant (plain models)",
        "ensemble": {
            "type": "weighted_majority_vote",
            "members": member_meta,
            "tie_break": "first-seen member order",
        },
        "fill_branch": True,
        "selection_note": (
            "Members and weights selected on the 46-question public dev set; "
            "dev result is stored in results/dev_ens_w_s7_reg_plain_synth2.json. "
            "Test labels were used only for the frozen final evaluation."
        ),
    }
    cfg_file = config_dir / "final_config.json"
    write_json(cfg_file, final_cfg)

    final_json = PREDICTIONS / "Predictions_mt5-base-zh-fill-ensemble_run01.json"
    run([
        PY, str(SRC / "finalize_submission.py"),
        "--predictions", str(ensemble_jsonl),
        "--output", str(final_json),
        "--model-id", "mt5-base-zh-fill-ensemble",
        "--model-version", "improved-ensemble",
        "--run-id", "run01",
        "--config", str(cfg_file),
        "--scored-jsonl", str(PREDICTIONS / "fill_test_predictions_scored.jsonl"),
    ])
    run([
        PY, str(SRC / "evaluate_fill_predictions.py"),
        "--split", "test",
        "--predictions", str(final_json),
        "--output", str(RESULTS / "test_fill_eval.json"),
    ])

    shutil.copyfile(ensemble_jsonl, PREDICTIONS / "fill_test_predictions.jsonl")
    wnames = tuple(sorted(weights.items()))
    dev_map = {
        tuple(sorted({"fb_s7": 1, "fb_reg": 1, "plain": 1, "synth": 2}.items())): "dev_ens_w_s7_reg_plain_synth2.json",
        tuple(sorted({"base": 1, "fb_s7": 1, "plain": 1, "synth": 2}.items())): "dev_ens_w_base_s7_plain_synth2.json",
    }
    dev_file = RESULTS / dev_map.get(wnames, "dev_ensemble_final.json")
    meta = {
        "model_id": "mt5-base-zh-fill-ensemble",
        "model_version": "improved-ensemble",
        "run_id": "run01",
        "test_file": str(final_json),
        "ensemble_jsonl": str(ensemble_jsonl),
        "members": member_meta,
        "dev_result_file": str(dev_file),
        "seconds_total": round(time.time() - t0, 2),
    }
    write_json(RESULTS / "fill_test_run_metadata.json", meta)
    print(json.dumps({"final_json": str(final_json), "members": member_meta}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
