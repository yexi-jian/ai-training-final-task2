# -*- coding: utf-8 -*-
"""独立核对 BERT 选择题测试结果：ID、答案、官方 textbench_eval 判分、汇总。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shixunceshi"))

from textbench_eval import TextBenchEvaluator  # noqa: E402


def main():
    bench = TextBenchEvaluator(split="test")
    raw = []
    per_task = {}
    for task in ("single", "multi"):
        pred_path = ROOT / "outputs" / f"bert_choice_{task}" / "test_predictions.jsonl"
        metrics_path = pred_path.parent / "test_metrics.json"
        rows = [json.loads(x) for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        correct = 0
        for r in rows:
            pred = r["pred"]
            gold = r["gold"]
            ok = (pred == gold) if task == "single" else (set(pred) == set(gold))
            correct += int(ok)
            raw.append({"id": r["id"], "prediction": pred, "status": "ok"})
        per_task[task] = {
            "predictions": len(rows), "correct": correct,
            "accuracy": round(correct / len(rows), 6),
            "metrics_file_accuracy": metrics["accuracy"],
            "consistent": correct == metrics["correct"] and len(rows) == metrics["total"],
            "missing_ids": len({q["id"] for q in rows if q["id"] not in set(bench.expected_ids)}),
        }
    submission = bench.build_submission(raw, model_id="bert-base-chinese-choice", model_version="baseline", run_id="test")
    official = submission["summary"]["by_type"]
    summary = {
        "model": "bert-base-chinese",
        "task": "选择题基线（单选+多选，无改进/无对比）",
        "single": per_task["single"],
        "multi": per_task["multi"],
        "official_scorer": {
            "single": official["single_choice"],
            "multi": official["multiple_choice"],
        },
        "note": "BERT 只负责选择题；textbench_eval 中 262 道填空未提交，不计入本文件结论。",
    }
    out = ROOT / "results" / "choice_baseline_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
