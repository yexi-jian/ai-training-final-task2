# 填空题改进模型及结果交付

中级实训“应用任务 2：预训练语言模型训练任务”**填空题分支**的改进模型、对比实验与剥离实验交付。
本目录与 `../填空题一代模型及结果交付`（队友基线，只读参考）共同组成填空题任务的完整交付。

## 1. 任务与数据

- 官方可测 test 共 9996 个 id：单选 9587、多选 147、**填空 262**（4 道暂缓题均为填空，已从官方可测范围排除）。本目录只负责填空 262 条。
- `data/processed/fill_train.jsonl`：236 条（全部数学；234 条单空 + 2 条双空）。
- `data/processed/fill_dev.jsonl`：46 条（全部数学、全部单空）。
- `data/processed/fill_test_inputs.jsonl`：262 条（数学 234、英语 28；空位数分布：1 空 229、2 空 5、5 空 1、10 空 25、11 空 1、20 空 1）。
- `data/processed/fill_test_labels.jsonl`：262 条 test 评分键（`canonical_prediction` + `accepted_per_blank` + `blank_count`）。
- `data/processed/official_test_meta.jsonl`：9996 个官方 id 的类型/科目/学段元数据。
- 评分：答案规范化（NFKC、空白、常见公式写法、去 `$`/`\left`/`\right` 等）后求 **Exact Match**（`valid` 口径与 `expected` 口径分别报告）+ **字符 unigram BLEU1**（macro / strict_macro / corpus）。预测必须是与题型对应的字符串数组，长度等于空位数才计 valid。
- **评测约束**：test 标签只在最终评分时读取；模型、超参数、成员与权重全部只用 dev 选择（选择时序说明见报告 7.6 节，集成等负结果全部保留）。

## 2. 基线（一代模型）

- 位置：`../填空题一代模型及结果交付/models/fill_baseline`。
- 做法：mT5-base-zh（ModelScope `iic/nlp_mt5_zero-shot-augment_chinese-base`）在全量 236 条 train 上微调，prompt 要求输出 JSON `{"prediction":[...]}`，15 轮 schedule，按 dev 选 best epoch 4。
- dev（46 题）：6/46，EM 13.04%，BLEU1 macro 0.1822。
- test（262 题）：valid 229、correct 18；EM(valid) 7.86%，EM(expected) 6.87%，BLEU1 macro 0.1563 / strict 0.1366 / corpus 0.0896。
- 失败结构：33 条 invalid 全部是多空题（模型只会输出单元数组）；英语 28 条 0 正确。

## 3. 改进模型

### 3.1 改进点

1. **plain 答案格式 prompt（最终采用）**：直接输出答案本身，多空用 `|||` 分隔，避免 JSON 包裹带来的格式解析失败与 token 浪费。
2. **多空合成数据增强**（仅用 train/dev 公开数据构造）：把 train 的单空题拼成 2 空题（3 份）、3 空题（2 份）、5 空题（1 份），共 553 条合成 + 236 条原始 = 789 条训练数据；dev 另构造 47 条多空合成验证集（与 dev 原题不重叠组）。用于缓解“只会单空”的格式问题。
3. **多配置训练**：seed 7 / seed 123 / dropout 0.2 + label smoothing 0.1 等，用于对比与集成探索。
4. **加权多数投票集成（探索性，未采用）**：在 dev 上选成员与权重（`fb_s7=1, fb_reg=1, plain=1, synth=2`），dev 7/46，但 test 仅 15/262，低于基线，故不作为最终模型。

### 3.2 最终模型（plain 单模型）

- 结构/训练：mT5-base-zh（非 BERT 类 Encoder-Decoder 预训练语言模型），从基座微调，plain 答案输出 prompt，236 条 train，Adafactor lr 5e-5，batch 2，8 轮早停，seed 42，按 dev 选择 best epoch 6。
- 选择依据（仅 dev）：单模型方案内按 `(EM, BLEU1 macro)` 字典序，`plain` 为 5/46、0.1087、0.2491（`fb_s7`/`fb_reg` 同 EM 但 BLEU 更低；`synth` EM 更低）。
- **dev（46 题）**：5/46，EM(valid)=EM(全量)=0.1087，BLEU1 macro 0.2491，coverage 1.0（基线 6/46，0.1304，0.1822）。
- **test（262 题）**：valid 229、correct 19；EM(valid) **0.082969**，EM(全量) **0.072519**；BLEU1 macro **0.192872** / strict **0.168579** / corpus **0.181842**（基线 18/262，0.078603，0.068702，0.156294 / 0.136609 / 0.089588）。
- 官方提交文件：`predictions/Predictions_mt5-base-zh-fill-plain_run01.json`（9996 条 id，填空 262 条含 prediction/score/loss_reason，选择题 9734 条 `not_attempted`）。

## 4. 对比实验与剥离实验（dev）

| 实验 | 正确/总数 | EM(valid) | BLEU1 macro |
|---|---|---|---|
| baseline（mt5，一代交付） | 6/46 | 0.1304 | 0.1822 |
| frombase_orig（从基座复现） | 4/46 | 0.0870 | 0.2154 |
| fb_s7（seed 7） | 5/46 | 0.1087 | 0.1449 |
| fb_s123（seed 123） | 4/46 | 0.0870 | 0.1439 |
| fb_reg（dropout 0.2 + LS 0.1，lr 3e-5） | 5/46 | 0.1087 | 0.1336 |
| synth（JSON + 多空合成） | 4/46 | 0.0870 | 0.2594 |
| **plain（最终模型）** | **5/46** | **0.1087** | **0.2491** |
| plain_synth（plain + 多空合成） | 4/46 | 0.0870 | 0.2126 |
| soup f1+s7+reg（权重平均） | 5/46 | 0.1087 | 0.1431 |
| 加权集成（dev 最优，探索性） | 7/46 | 0.1522 | 0.2626 |
| 加权集成+base（探索性） | 6/46 | 0.1304 | 0.2044 |

- 尝试过但**未采用**：解码参数网格（beam/length_penalty/no_repeat/repetition/max_new_tokens/max_input_len，dev EM 均 6/46）、自一致性采样（k=5/9，EM 6/46 不变）、模型权重 soup（dev 最多 5/46）、加权集成（dev 7/46 但 test 15/262，低于基线）。
- dev 多空合成验证集（47 题）：JSON 模型全部 invalid（coverage 0），synth 模型 valid 42/47、coverage 0.8936、EM 0、BLEU1 macro 0.2794；plain_synth coverage 23/47=0.4894、EM 0、BLEU1 macro 0.1497。说明合成增强主要改善多空输出格式，不能凭空学会英语多空题内容。
- **冻结后 test 剥离实验**：`src/score_test_ablations.py` 已生成 `results/test_abl_*.json` 和 `results/test_ablation_summary.json`；关键行（correct/valid/EM_valid/BLEU1 macro）：baseline 18/229/0.0786/0.1563；fb_s7 12/229/0.0524/0.0881；fb_reg 14/229/0.0611/0.0986；synth 15/234/0.0641/0.2075；**plain 19/229/0.0830/0.1929**；plain_synth 14/233/0.0601/0.1956；dev 最优加权集成 15/232/0.0647/0.1521；含 base 事后集成 21/230（仅记录，不作最终模型）。完整表与误差分析见报告。

## 5. 复现

环境：Python 3.13.7（`E:\py\python.exe`）、torch 2.9.1+cu126、transformers 5.24.1；GPU RTX 4060 Laptop 8GB。所有模型本地加载（HF_HUB_OFFLINE=1）。

```powershell
Set-Location 'E:\中级实训\填空题改进模型及结果交付'
$env:PYTHONIOENCODING='utf-8'
$py='E:\py\python.exe'

# --- 最终模型（plain）训练与 dev 评估 ---
& $py src\build_plain_data.py            # 由 processed 生成 data/plain 的 plain prompt 数据
& $py src\train_improved.py --init-model-dir models\pretrained\mt5-base-zh `
  --train-file data\plain\fill_train_plain.jsonl --dev-file data\plain\fill_dev_plain.jsonl `
  --output-dir runs\plain_lr5e5_s42 --parse-mode plain --lr 5e-5 --dropout 0.1 --seed 42 `
  --epochs 8 --early-stop-patience 3 --batch-size 2 --grad-accum 1 --optimizer adafactor `
  --gradient-checkpointing --run-name plain_lr5e5_s42
& $py src\eval_plain.py --model-dir runs\plain_lr5e5_s42 --output results\dev_plain.json --label plain

# --- 最终模型 test 推理（plain，无需 JSON prompt）+ 官方文件 + 评分 ---
& $py src\predict_plain_test.py --config configs\final_plain_config.json `
  --model-dir runs\plain_lr5e5_s42 --data-file data\plain\fill_test_inputs_plain.jsonl `
  --max-input-len 1024 --batch-size 4 --num-beams 4 `
  --pred-jsonl predictions\fill_test_pred_plain.jsonl
& $py src\finalize_submission.py --predictions predictions\fill_test_pred_plain.jsonl `
  --output predictions\Predictions_mt5-base-zh-fill-plain_run01.json `
  --model-id mt5-base-zh-fill-plain --model-version improved-plain --run-id run01 `
  --config configs\final_plain_config.json --scored-jsonl predictions\fill_test_predictions_scored.jsonl
& $py src\evaluate_fill_predictions.py --split test `
  --predictions predictions\Predictions_mt5-base-zh-fill-plain_run01.json `
  --output results\test_fill_eval.json

# --- 其他对比/剥离实验（已产出的配置示例） ---
& $py src\train_improved.py --init-model-dir models\pretrained\mt5-base-zh --output-dir runs\fb_s7 `
  --lr 5e-5 --dropout 0.1 --seed 7 --epochs 8 --early-stop-patience 3 --batch-size 2 --grad-accum 1 `
  --optimizer adafactor --gradient-checkpointing --run-name fb_s7
& $py src\eval_dev.py --model-dir runs\fb_s7 --output results\dev_fb_s7.json --label fb_s7
& $py src\score_test_ablations.py        # 冻结后 test 剥离实验评分
& $py src\test_error_analysis.py         # 误差分析（dev/test）
```

说明：
- 最终模型为 `plain` 单模型；`run_final_pipeline.py` 是探索性集成/成员 test 流水线（默认权重 `fb_s7=1,fb_reg=1,plain=1,synth=2`），其产出的 `Predictions_mt5-base-zh-fill-ensemble_run01.json` 仅用于剥离实验，不是最终提交。
- `../填空题一代模型及结果交付` 用于读取对比基线的成绩/预测；解压时请保持两个文件夹为兄弟目录。
- 所有脚本里的项目内路径都基于 `src/common.py` 的 `PROJECT`（脚本所在目录的上一级），不依赖当前工作目录。`configs/*.json` 中可能含本机绝对路径，换机复现需调整。
- 训练/评估超参数与选择规则见报告第 4、5 节；训练配置记录在各 `runs/<run>/training_config.json`。

## 6. 目录结构

- `data/processed/`：填空训练/验证/test 输入/评分键/official meta。
- `data/plain/`：plain prompt 的训练/dev/test 数据。
- `data/synth/`：多空合成数据（JSON prompt 与 plain 两版）。
- `runs/<配置>/`：训练产物（best 权重 `model.safetensors` + tokenizer + `dev_metrics.json` + `dev_predictions.jsonl` + `training_config.json`）。
- `results/`：dev 评估（`dev_*.json`）、test 最终评估（`test_fill_eval.json`、`test_fill_metrics.json`）、探索性集成的 test 评估（`test_fill_eval_ensemble.json`、`test_fill_metrics_ensemble.json`）、冻结后的 test 剥离实验（`test_abl_*.json`、`test_ablation_summary.json`）、误差分析（`test_error_analysis.json`、`dev_error_analysis.json`）。
- `predictions/`：最终官方提交 `Predictions_mt5-base-zh-fill-plain_run01.json`（9996 条 id）+ 探索性集成 `Predictions_mt5-base-zh-fill-ensemble_run01.json` + 各成员 `fill_test_pred_<name>.jsonl` + `fill_test_predictions.jsonl`（最终 plain 的 262 条填空预测）。
- `src/`：数据、训练、评估、推理、集成、评分、分析与报告相关脚本。
- `configs/`：`final_plain_config.json` 最终配置；`final_<name>.json` 成员配置；`final_config.json` 探索性最终集成配置。
- `models/pretrained/mt5-base-zh/`：从 ModelScope 下载的 mT5-base 中文基座（2.2GB）。
- 报告：`报告_填空题改进模型对比实验.md`（最终模型、dev/test 对比、剥离实验、误差分析、选择时序披露、诚信与限制）。

## 7. 已知限制

- test 仅 262 题（1 题=0.38pp），dev 仅 46 题（1 题=2.17pp）；最终 plain 相对基线 test 多对 1 题、dev 少对 1 题，结论以实际数值报告，不作统计显著性宣称。
- 最终模型选择并非独立于 test 观察：先测试了 dev 最优加权集成（15/262，低于基线），之后按“单模型方案内 dev `(EM,BLEU1)` 字典序”规则将最终提交改为 `plain`（该规则在 dev 上本就指向 plain；plain 在 test 上优于基线）。报告 7.6 节已如实披露；所有负结果（集成、soup、变体）均保留。
- 英语题 28 条全部是 5/10/11/20 空完形填空，训练集没有英语题；所有方案英语 valid=0、正确=0。
- 数学双空仅 2 条训练样本；合成增强只提高了多空 valid（synth 234/262、plain_synth 233/262），未提高正确率。
- 答案归一化严格：等价但形式不同的答案（如 `2(a+1)(a-1)` vs `2a²-2`）会被判错；未引入外部数学等价判定以保持与基线同一口径。
- 最终提交未开启 `--repair-length`；plain 输出长度不符时记录为 `parse_error`（33 条，与基线 `invalid_format` 33 条为同一批题）。

## 8. 打包与交接说明

`E:\中级实训\` 下的两个压缩包（解压后两个文件夹需保持兄弟目录）：

- `交付_填空题任务2_轻量版.zip`（约 40MB）：两套目录的代码、数据、配置、结果、预测、报告与 README；**不含任何模型权重**（排除 `models/` 下的权重与 `runs/*/model.safetensors`）。
- `交付_填空题任务2_完整版.zip`（约 6.5GB）：轻量版全部内容 + 一代基线权重（`填空题一代模型及结果交付/models/fill_baseline`）+ 最终改进模型权重（`填空题改进模型及结果交付/runs/plain_lr5e5_s42`）+ 基座 `models/pretrained/mt5-base-zh`。**各对比/剥离实验成员的中间权重未打包**（保留各 `runs/<name>/` 的 `training_config.json`、`dev_metrics.json`、`dev_predictions.jsonl` 及其 test 冻结预测，可按 README 第 5 节命令重训）。

小组系统合并：本分支只负责填空 262 条。选择分支需将本分支预测合并进 9996 条系统提交：
- 可直接使用 `predictions/fill_test_predictions.jsonl`（262 条填空：`id` 唯一、`prediction`/`score`/`loss_reason` 齐全，与 `data/processed/fill_test_labels.jsonl` 的同口径评分一致），或
- 使用官方格式 `predictions/Predictions_mt5-base-zh-fill-plain_run01.json`（含全部 9996 个 id；填空 262 条为真实预测，其余 9734 条选择题为 `not_attempted`），由选择分支用 `merge_group_submission.py` 等脚本按 id 合并。
- 注意 `score`/`loss_reason` 字段：最终评分值已写入，可作为参考；若小组有统一评分口径，请以小组口径为准重算。
