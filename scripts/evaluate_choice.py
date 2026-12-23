# -*- coding: utf-8 -*-
"""在文字题库选择题测试集上评估 BERT 基线。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.choice_data import load_choice_examples  # noqa: E402
from src.choice_model import load_model_and_tokenizer, ChoiceDataset, make_collate  # noqa: E402
from scripts.train_choice import predict_to_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test-file", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    task = cfg.get("task", "single")
    test_file = Path(args.test_file or cfg["test_file"])
    output_dir = Path(args.output_dir or cfg["output_dir"])
    max_length = args.max_length or cfg.get("max_length", 384)
    max_options = cfg.get("max_options", 5)
    threshold = args.threshold if args.threshold is not None else cfg.get("threshold", 0.5)
    if not test_file.exists():
        raise SystemExit(f"找不到测试集：{test_file}")
    examples = load_choice_examples(test_file)
    if task == "multi":
        for ex in examples:
            ex["label"] = [1 if i in ex["answer_indices"] else 0 for i in range(len(ex["options"]))]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model_and_tokenizer(cfg["model_name_or_path"], local_files_only=bool(cfg.get("local_files_only", False)))
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model._tokenizer_for_prediction = tokenizer
    output_dir.mkdir(parents=True, exist_ok=True)
    out = predict_to_file(model, examples, device, max_length, max_options, task, threshold,
                          output_dir / "test_predictions.jsonl", args.batch_size)
    metrics = {
        "task": task, "metric": "accuracy" if task == "single" else "exact_match",
        "accuracy": out["accuracy"], "correct": out["correct"], "total": out["total"],
        "threshold": threshold, "checkpoint": str(args.checkpoint), "test_file": str(test_file),
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
