# 填空题一代模型及结果交付

本目录是《人工智能实训（中级）》期末任务 2「预训练语言模型训练任务」的
**填空题分支 Baseline** 交付物。模型训练、开发集调试和测试推理均遵循
`文字题库模型评测要求.md`；本目录不包含改进方案和消融实验（由第三位同学负责）。

> **精简交接版说明**：为减小交接体积，已从本目录移除两个各约 2.2GB 的额外权重目录
> `models/pretrained/`（基础权重）和 `models/dapt_mt5/`（未被选为最终 Baseline 的
> DAPT checkpoint），以及汇总专用的交接单和合并脚本。最终 Baseline checkpoint
> `models/fill_baseline/` 可独立加载；基础权重的来源仍记录在下文，必要时可从
> ModelScope 重新获取，DAPT 训练记录仍保留在 `logs/` 和 `results/` 中。

## 1. 交付摘要

| 项目 | 结果 |
|---|---:|
| 可用填空题 | 544（train 236 / dev 46 / test 262） |
| 测试集整体文件 | 覆盖 9,996 个官方 test ID；填空题 262 条，其余选择题 9,734 条为 `not_attempted` |
| 最终模型 | mT5-base（中文二次预训练权重）直接微调 |
| dev（46 题） | EM **13.04%**（6/46），BLEU-1 macro **0.1822**，有效率 100% |
| test（262 填空） | 有效 **229**，正确 **18**，EM（有效）**7.86%**，EM（应测）**6.87%**，BLEU-1 macro（有效）**0.1563** |
| test 有效覆盖率 | 87.40%（33 道多空题输出数组长度不符，记为 `invalid_format`） |

官方格式文件：`predictions/Predictions_mt5-base-zh-fill_run01.json`，
已通过 `src/validate_fill_submission.py` 校验。

## 2. 数据

来源为工作区中的 `测试版/` 与 `mT5微调数据/`。暂缓复核 5 道题全部为填空题，
已从以下可用数据中排除：

| 划分 | 原始填空题 | 暂缓复核 | 可用填空题 | 空位数分布 |
|---|---:|---:|---:|---|
| train | 237 | 1 | 236 | 1 空 234、2 空 2 |
| dev | 46 | 0 | 46 | 全部 1 空 |
| test | 266 | 4 | 262 | 1 空 229、2 空 5、5 空 1、10 空 25、11 空 1、20 空 1 |

学科与学段：

- train/dev 的填空题全部是数学；
- test 填空题中数学 234 条、英语 28 条；学段为初中 135、高中 127。

这意味着测试集存在明显的分布偏移：train/dev 没有英语填空题，也没有超过 2 空的
训练样本。该偏移直接解释了测试集后面的错误模式。

处理后的文件在 `data/processed/`：

- `fill_train.jsonl`、`fill_dev.jsonl`：包含题目、`target`、标准答案和 `accepted_per_blank`；
- `fill_test_inputs.jsonl`：只有测试输入；
- `fill_test_labels.jsonl`：测试评分键；
- `official_test_meta.jsonl`：9,996 个官方 test ID 的题型、学科、学段；
- `dapt_corpus.jsonl`：9,999 条训练集题目+选项文本（不含答案，不含 test）。

测试集标准答案只由评分程序在推理完成后读取；训练和 dev 调试均不使用 test 标签。

## 3. 预训练模型与二次预训练

### 3.1 基础模型

选用 ModelScope 的
`iic/nlp_mt5_zero-shot-augment_chinese-base`：

- 架构为 mT5-base，约 5.8 亿参数，属于非 LLM 的预训练 encoder-decoder；
- 该权重以 mT5-base 为基础，在 3000 万条中文任务数据上继续训练过，具备中文二次预训练基础；
- 精简交接版未包含该基础权重；其来源为 ModelScope 的 `iic/nlp_mt5_zero-shot-augment_chinese-base`。

### 3.2 额外域适应去噪预训练（DAPT）

按任务书的预训练/二次预训练要求，在训练集的 9,999 条题目文本上执行了 1 个 epoch
的 token-masking denoising 域适应预训练：

- 输入：随机将 15% token 替换为 `<unk>`；
- 目标：还原原始题目文本；
- 超参：max length 256，batch 4，梯度累积 4，Adafactor，lr 1e-4，1 epoch；
- 结果：训练 loss 0.6233；该 checkpoint 未选为最终 Baseline，精简交接版已移除，但训练日志保留。

从该 DAPT checkpoint 再做填空题监督微调后，dev EM 为 10.87%、BLEU-1 macro 0.1341，
**低于直接微调的 13.04% / 0.1822**。因此最终 Baseline 采用直接微调版本。
训练集和 dev 上的所有对比记录见
`results/training_experiments.json` 与 `logs/`。

## 4. 填空题监督微调

最终选中的配置（`configs/fill_baseline.json`）：

| 项目 | 值 |
|---|---|
| 初始化 | `iic/nlp_mt5_zero-shot-augment_chinese-base`（精简包不含基础权重） |
| 模型输出 | `models/fill_baseline/` |
| max input / max target | 512 / 128 |
| batch / gradient accumulation | 2 / 1（有效 batch 2） |
| optimizer / lr | Adafactor / 5e-5 |
| warmup / weight decay | 10% / 0.01 |
| dropout | 0.1 |
| epochs | 15，dev 早停（patience 5） |
| best epoch | 4 |
| 生成 | beam=4，按 `blank_count` 设 `max_new_tokens` |
| seed | 42 |

训练参数选择依据 dev 集，不接触 test 标签。四个训练配置的 dev 结果：

| 初始化与配置 | best epoch | dev EM | dev BLEU-1 macro |
|---|---:|---:|---:|
| 直接微调，lr 1e-4，dropout 0.1，有效 batch 8 | 2 | 10.87% | 0.1365 |
| 直接微调，lr 5e-5，dropout 0.2，有效 batch 8 | 5 | 13.04% | 0.1635 |
| **直接微调，lr 5e-5，dropout 0.1，有效 batch 2** | **4** | **13.04%** | **0.1822** |
| DAPT 后微调，lr 5e-5，dropout 0.1，有效 batch 2 | 4 | 10.87% | 0.1341 |

dev 集选择同时看 EM 和 BLEU-1；前三个直接微调中，两个 13.04% 的方案按 BLEU-1
选择了最后一项。

## 5. 评价口径

### 5.1 `fill_blank` EM

- 使用 `评分键` 中的 `accepted_per_blank` 做逐空比较；
- 文本先做 Unicode NFKC、去首尾空白；数学答案再去除空白、`\left`/`\right` 和
  `\dfrac`/`\tfrac` 形式差异；
- 多空题按空位顺序比较，所有空都正确才得 1 分；
- 模型输出不是合法数组、或数组长度与 `blank_count` 不符，记为
  `invalid_format`，该题不计入有效作答。

课程组在正式评测前的完整数学等价/数值容差/单位规则没有随学生包提供；本目录的
EM 是上述保守口径，若官方评分器使用更宽的等价规则，官方主成绩可能高于这里报告的数值。

### 5.2 BLEU-1

- 字符级 unigram BLEU-1；
- 每题用预测的答案串拼接与标准答案串拼接比较，再对题目求 macro 平均；
- 表里同时给出 `strict_macro`（格式无效题按 0 计）和 `macro`（只对有效题计算）。
  官方任务要求的 BLEU-1 采用有效题上的 macro；具体结果见 `results/fill_test_metrics.json`。

## 6. 成绩

### 6.1 dev（46 道数学填空题）

- 有效 46，正确 6，EM **13.04%**；
- BLEU-1 macro **0.1822**（corpus 0.0572）；
- 覆盖率 100%，异常率 0%。

### 6.2 test（262 道填空题）

- 应测 262，已尝试 262，有效 229，正确 18；
- 有效作答上的 EM **7.86%**（18/229）；
- 按全部应测计算的 EM **6.87%**（18/262）；
- 有效覆盖 87.40%，异常 33 条；33 条全部是多空题：
  - 28 条英语多空题（25 道 10 空、1 道 11 空、1 道 20 空、1 道 5 空）；
  - 5 条数学 2 空题；
  - 模型均输出了只有 1 个元素的数组，因此被严格记为 `invalid_format`，没有做长度补全；
- BLEU-1 macro（有效）**0.1563**，strict macro 0.1366，corpus 0.0896。

测试集只在前述配置冻结后运行了一次；没有根据测试结果修改模型、提示词、解码或评分规则。
多空题全部失败的根因是训练集只有 2 道 2 空题，且没有英语填空题；这不是测试提交格式 bug。

## 7. 官方 test 文件

文件：`predictions/Predictions_mt5-base-zh-fill_run01.json`

- `model_id = mt5-base-zh-fill`，`model_version = v1`，`run_id = run01`，`split = test`；
- 9,996 条记录，ID 与 `official_test_meta.jsonl` 完全一致；
- 填空题 262 条有最终预测或明确的异常状态；选择题 9,734 条为
  `prediction=null, score=null, loss_reason="not_attempted"`；
- 文件内 `summary` 与 9,996 条逐题记录一致，已通过 `validate_fill_submission.py`；
- `task2_metrics` 额外记录填空题 EM 与 BLEU-1。

本文件是**填空题分支文件**，有效覆盖率只有 2.29%；最终 9,996 条小组系统文件必须
与选择题分支合并后才能得到完整作答。不要把 `not_attempted` 的选择题当成最终结果。

## 8. 目录与复现

```text
填空题一代模型及结果交付/
├─ README.md
├─ 工作计划.md
├─ requirements.txt
├─ configs/fill_baseline.json
├─ data/processed/
├─ models/
│  └─ fill_baseline/
├─ src/
│  ├─ prepare_data.py
│  ├─ dapt_mt5.py
│  ├─ train_fill.py
│  ├─ predict_fill_test.py
│  ├─ evaluate_fill_predictions.py
│  ├─ scoring.py
│  └─ validate_fill_submission.py
├─ predictions/
├─ results/
└─ logs/
```

常用命令：

```powershell
# 1. 数据
D:\python\python.exe src\prepare_data.py

# 精简包未包含基础权重；如需重训 Baseline，请先从 ModelScope 重新获取
# `iic/nlp_mt5_zero-shot-augment_chinese-base`，再运行 src/train_fill.py。

# 2. 推理冻结后的 test
D:\python\python.exe src\predict_fill_test.py --max-input-len 1024 --batch-size 4 --num-beams 4

# 3. 独立评价与文件校验
D:\python\python.exe src\evaluate_fill_predictions.py --split test `
  --predictions predictions\fill_test_predictions.jsonl
D:\python\python.exe src\validate_fill_submission.py `
  --file predictions\Predictions_mt5-base-zh-fill_run01.json
```

## 9. 给第三位同学的交接

- 最终 Baseline checkpoint：`models/fill_baseline/`；
- dev 基线：EM 13.04%，BLEU-1 macro 0.1822（`results/fill_dev_metrics.json`）；
- 统一评价脚本：`src/evaluate_fill_predictions.py`、`src/scoring.py`；
- test 提交文件：`predictions/Predictions_mt5-base-zh-fill_run01.json`；
- 冻结配置：`configs/fill_baseline.json`；
- 训练/调试记录：`logs/`、`results/training_experiments.json`。
- 交接单：`交接_给第三位同学.md`。

改进方案必须在 dev 上调试；不要把 test 标签用于训练或调参。最终小组系统需要
与选择题分支合并成 9,996 条完整文件。

## 10. 已知限制

- 填空题训练集只有 236 道，且全部为数学；测试集有 28 道英语填空题和 33 道多空题，
  测试分布明显超出训练/dev 覆盖，因此测试 EM 低于 dev。
- 当前模型对多空题的五类输出（2/5/10/11/20 空）全部没有正确输出数组长度；这是
  本 Baseline 的主要失败模式，也是改进组最直接的提升点。
- 课程组完整的数学等价、数值容差和单位规则尚未随学生包提供；本次 EM 结果偏保守。
- 本目录没有改进方案、消融实验和期末报告正文；这些由第三位同学/汇总同学完成。
