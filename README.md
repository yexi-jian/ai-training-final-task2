# 人工智能实训（中级）期末 · 应用任务二

预训练语言模型（非 LLM）在 K12 文字题上的训练与评测。仓库包含 BERT 单选题、多选题基线，mT5 填空题基线及 plain 改进、对比实验，以及 Qwen2.5-7B-Instruct、Qwen3.5-9B 的本地基础评测代码与结果。

本仓库是代码与结果交付，**不包含模型权重、原始题库/图片、报告和 PPT**。

## 结果概览

| 分支 | 结果 |
|---|---|
| BERT 单选（bert-base-chinese） | test 3,586 / 9,587，准确率 37.40% |
| BERT 多选（bert-base-chinese） | 有效 140 条中 6 条正确，4.29%；147 条中 7 条空预测记为 invalid_format；按全部 147 条为 4.08% |
| 填空基线（mT5-base-zh + JSON prompt） | dev 6/46，EM 13.04%，BLEU-1 0.1822；test valid 229/262、correct 18，EM(valid) 7.86%、EM(全量) 6.87%、BLEU-1 0.1563 |
| 填空最终 plain（直接输出答案，多空用 `|||`） | dev 5/46，EM 10.87%，BLEU-1 0.2491；test valid 229/262、correct 19，EM(valid) 8.30%、EM(全量) 7.25%，BLEU-1 macro 0.1929 / strict 0.1686 / corpus 0.1818 |
| 小组最终提交（官方 textbench_eval 重算） | 9,996 个 ID；有效 9,956；正确 3,614；总体 36.30%；题型宏平均 17.10% |
| Qwen2.5-7B-Instruct 基础评测 | 总体 72.36%，题型宏平均 41.89% |
| Qwen3.5-9B 基础评测 | 总体 77.23%，题型宏平均 47.74% |

填空分支自带保守字符串评分的 test EM 为 baseline 18/229 → plain 19/229；官方 `textbench_eval` 允许数学等价写法，重算为 21/229 → 22/229。最终小组提交统一采用官方重算口径。

## 目录

- `src/`、`scripts/`、`configs/`、`tests/`：BERT 选择题数据转换、训练、预测、Qwen 评测与最终合并/复核脚本。
- `results/`：小组最终提交、Qwen 提交、原始输出及各类 summary JSON。
- `outputs/`：BERT 训练/评测日志和小型指标 JSON（**不含模型检查点**）。
- `填空题一代模型及结果交付/`：填空题基线源码、配置、日志、结果与预测。
- `填空题改进模型及结果交付/`：plain、多空合成、seed/正则、soup/集成等实验源码、配置、日志、结果与预测。
- `dataset_docs/`：本组 1,200 题自建数据的说明、schema 与校验报告（原始题目和图片不在仓库中）。
- `requirements.txt`：主分支依赖；填空题分支的依赖见各自目录的 `requirements.txt` 或 `README.md`。

## 数据与权重

仓库没有上传以下大文件：

- `models/`、`runs/` 中的模型权重（共约 30GB）；
- `shixunceshi/` 老师提供的文字题库与评分工具；
- `dataset/` 的原始题目与图片；
- `data/`、`runs/` 中的训练输入、检查点；
- 报告、PPT、压缩包。

本地复现时，请将课程提供的 `shixunceshi/` 放回仓库根目录，将下载的 `models/Qwen2.5-7B-Instruct`、`models/Qwen3.5-9B-text` 放回 `models/`，并从各自的公开来源获取预训练权重。数据路径、模型路径均与原工作区保持一致。

## 主分支复现命令

在项目根目录（PowerShell）执行，必要时先安装依赖：

```powershell
python -m pip install -r requirements.txt

# 1. 从课程提供的 shixunceshi 生成选择题数据
python scripts/prepare_textbench_choice.py --root shixunceshi --out data/choice

# 2. BERT 单选 / 多选基线
python scripts/train_choice.py --config configs/bert_single.json --batch-size 12 --max-length 256
python scripts/train_choice.py --config configs/bert_multi.json --batch-size 4 --max-length 256 --epochs 15 --learning-rate 5e-5
python scripts/evaluate_choice.py --config configs/bert_single.json --checkpoint outputs/bert_choice_single/best.pt
python scripts/evaluate_choice.py --config configs/bert_multi.json --checkpoint outputs/bert_choice_multi/best.pt

# 3. Qwen 基础评测（示例；按本地模型路径调整）
python scripts/run_qwen_textbench.py --model-dir models/Qwen2.5-7B-Instruct --model-id Qwen2.5-7B-Instruct --arch causal --batch-size 16 --max-input-tokens 1024 --max-new-tokens 32 --raw-output results/qwen25_7b_test.raw.jsonl --output results/Predictions_Qwen2.5-7B-Instruct_test.json

# 4. 合并与官方复核
python scripts/merge_group_submission.py
python scripts/verify_final_results.py
```

Qwen3.5 的文本权重抽取脚本见 `scripts/extract_qwen35_text.py`，完整参数见 `README` 和 `scripts/run_qwen_textbench.py`。填空题的复现步骤、模型下载来源及实验记录见 `填空题一代模型及结果交付/README.md` 和 `填空题改进模型及结果交付/README.md`。

## 说明

- BERT 单选题、多选题为原始基础基线，没有做 FGM、标签平滑、数据增强或集成。
- mT5 最终方案为 plain 输出格式；多空合成、seed、正则化、权重 soup、加权集成、解码参数网格和自一致性采样等作为对比/剥离实验保留在 `填空题改进模型及结果交付/results/` 中。
- 填空题最终方案的选择在观察到 test 结果后作出，详见 `填空题改进模型及结果交付/README.md` 的选择时序说明。
- Qwen3.5-9B 在 8GB 显存下使用从官方多模态权重抽取的纯文本 `Qwen3_5ForCausalLM` 权重，视觉塔不参与文字评测。
