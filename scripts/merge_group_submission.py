# -*- coding: utf-8 -*-
"""合并小组最终提交：BERT 选择题（单选+多选） + 填空题最终改进模型 plain。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "shixunceshi"))
from textbench_eval import TextBenchEvaluator, ANOMALY_REASONS  # noqa: E402


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    bench = TextBenchEvaluator(split="test")
    choice = {}
    for task in ("single", "multi"):
        path = ROOT / "outputs" / f"bert_choice_{task}" / "test_predictions.jsonl"
        for r in read_jsonl(path):
            choice[r["id"]] = {"id": r["id"], "prediction": r["pred"], "status": "ok"}

    fill_path = ROOT / "填空题改进模型及结果交付" / "predictions" / "Predictions_mt5-base-zh-fill-plain_run01.json"
    fill_data = json.loads(fill_path.read_text(encoding="utf-8"))
    fill = {r["id"]: r for r in fill_data["predictions"] if r.get("loss_reason") != "not_attempted"}

    raw = []
    missing_choice, missing_fill = [], []
    for qid in bench.expected_ids:
        qtype = bench.keys[qid].get("question_type")
        if qtype in ("single_choice", "multiple_choice"):
            r = choice.get(qid)
            if r is None:
                missing_choice.append(qid)
                raw.append({"id": qid, "prediction": None, "status": "missing_prediction"})
            else:
                raw.append(r)
        elif qtype == "fill_blank":
            r = fill.get(qid)
            if r is None:
                missing_fill.append(qid)
                raw.append({"id": qid, "prediction": None, "status": "missing_prediction"})
            else:
                reason = r.get("loss_reason")
                status = reason if reason in ANOMALY_REASONS else ("ok" if r.get("prediction") is not None else "missing_prediction")
                raw.append({"id": qid, "prediction": r.get("prediction"), "status": status})
        else:
            raw.append({"id": qid, "prediction": None, "status": "invalid_format"})

    config = {
        "source_choice": "BERT baseline: outputs/bert_choice_single, outputs/bert_choice_multi",
        "source_fill": "填空题改进模型及结果交付/predictions/Predictions_mt5-base-zh-fill-plain_run01.json",
        "fill_model": "mT5-base-zh + plain answer prompt (final improved)",
        "choice_model": "bert-base-chinese baseline",
        "scoring": "shixunceshi/textbench_eval.py",
        "choice_anomalies": "BERT multi 7 条空预测记为 invalid_format",
        "fill_anomalies": "plain 模型 33 条 parse_error",
    }
    submission = bench.build_submission(
        raw,
        model_id="group-choice-bert_fill-mt5-plain",
        model_version="choice-bert-baseline + fill-mt5-plain",
        run_id="group-final-test",
        config=config,
    )
    out = ROOT / "results" / "Predictions_group_choice-BERT_fill-mT5-plain_test.json"
    out.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "sources": config,
        "missing_choice": len(missing_choice),
        "missing_fill": len(missing_fill),
        "summary": submission["summary"],
        "note": "选择题来自 BERT 单选/多选基线；填空题来自对方最终 plain 模型；使用官方 textbench_eval 统一重算。",
    }
    (ROOT / "results" / "final_group_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", out)
    print("missing_choice", len(missing_choice), "missing_fill", len(missing_fill))
    print(json.dumps(submission["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
