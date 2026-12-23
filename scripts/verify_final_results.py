# -*- coding: utf-8 -*-
"""最终交付复核：BERT 选择题 + 两个 Qwen 基础评测。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shixunceshi"))
from textbench_eval import TextBenchEvaluator  # noqa: E402


def main():
    bench = TextBenchEvaluator(split="test")
    expected = set(bench.expected_ids)
    qwen = {}
    for label, path in [
        ("Qwen2.5-7B-Instruct", ROOT / "results" / "Predictions_Qwen2.5-7B-Instruct_test.json"),
        ("Qwen3.5-9B", ROOT / "results" / "Predictions_Qwen3.5-9B_test.json"),
    ]:
        data = json.loads(path.read_text(encoding="utf-8"))
        preds = data.get("predictions", [])
        ids = [p["id"] for p in preds]
        rescored = bench.evaluate_submission(path)
        same_summary = rescored["summary"] == data["summary"]
        qwen[label] = {
            "model_id": data.get("model_id"),
            "config": data.get("config"),
            "predictions": len(preds),
            "unique_ids": len(set(ids)),
            "missing_ids": len(expected - set(ids)),
            "extra_ids": len(set(ids) - expected),
            "summary": data["summary"],
            "official_rescore_equal": same_summary,
        }
        print(label, "n", len(preds), "unique", len(set(ids)), "missing", len(expected - set(ids)),
              "rescore_equal", same_summary)

    bert = json.loads((ROOT / "results" / "choice_baseline_summary.json").read_text(encoding="utf-8"))
    group_path = ROOT / "results" / "final_group_summary.json"
    group = json.loads(group_path.read_text(encoding="utf-8")) if group_path.exists() else None
    final = {
        "test_set": "shixunceshi/mT5微调数据/test.json",
        "expected": 9996,
        "bert_choice": {"single": bert["single"], "multi": bert["multi"],
                        "official_scorer": bert["official_scorer"]},
        "qwen_basic": qwen,
        "group_final": group,
        "notes": [
            "Qwen3.5-9B 为避免 8GB 显存加载多模态视觉塔，使用从官方多模态检查点抽取的 Qwen3_5ForCausalLM 文本权重；纯文本评测口径不变。",
            "BERT 只负责选择题，不含填空。",
            "没有做模型改进、模型对比、加分任务、报告或 PPT。",
        ],
    }
    out = ROOT / "results" / "final_summary.json"
    out.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", out)


if __name__ == "__main__":
    main()
