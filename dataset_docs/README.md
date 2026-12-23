# 初中数学选择填空数据集（模板版）

本目录是按《高考数据集 JSON 模板》的字段和格式转换得到的初中数学中考题数据集。模板仅用于确定结构；数据学段为初中，不是高考数据。

## 数据规模

- 总题数：1200
- 单选题：800
- 填空题：400
- 含图题：1084
- 图片引用：5004
- 唯一图片文件：4922
- 多空题已完成答案槽：16

题目 ID 保持原冻结数据集的 `M000001`–`M001200` 不变。`id_registry.json` 提供从“原试卷 docid#题号”到题目 ID 的稳定映射。

## 文件目录

```text
dataset/
├─ questions.jsonl          正式数据集，1200 条，一行一个 JSON 对象
├─ question.schema.json     正式数据集使用的 JSON Schema
├─ id_registry.json         原试卷题号与稳定题目 ID 的映射，共 1200 项
├─ conversion_report.json   模板转换统计、源文件哈希和图片处理统计
├─ validation_report.json   转换后 Schema 与完整性校验结果
├─ README.md                本目录说明和数据使用约定
└─ images/                  题目与选项引用的图片资源
   └─ <试卷名>/
      └─ question/
         └─ <图片编号>.png
```

评测时以 `questions.jsonl` 为入口。题干或选项中的 Markdown 图片路径均相对于本目录，例如 `images/试卷名/question/rId12.png`。

## 文件说明

- `questions.jsonl`：正式数据，一行一条，UTF-8，可直接流式读取。
- `question.schema.json`：本数据集使用的 JSON Schema。
- `README.md`：数据集目录、字段和使用要求的说明。
- `images/`：被题目或选项引用的图片，路径均相对于本目录。
- `id_registry.json`：原卷题号与稳定题目 ID 的映射。
- `conversion_report.json`：转换统计、源文件哈希和图片处理结果。
- `validation_report.json`：转换后的自动校验结果。

## 字段约定

- 未知标量统一为 `null`，未知数组为 `[]`，填空题 `choices` 为 `{}`。
- `answers` 对选择题存正确选项编号；对填空题存完整可接受答案。
- 16 道多空题的 `metadata.answer.answer_slots` 已按题干空位顺序完整拆分。
- `img_url` 只保存第一张题干主图；所有图片都在 `metadata.assets` 中登记。
- 题干和选项内的图片使用 Markdown 相对路径，例如 `![图1](images/.../rId12.png)`。原路径中的英文括号已替换为中文全角括号，避免 Markdown 解析截断；原路径保存在 `metadata.extensions.original_media_paths`。
- `knowledge_points`、`difficulty` 等尚无可靠标注的字段保持为空，不臆造标签。
- `license`、考试日期、分值、时长等无法从现有材料确认的信息保持为 `null`。

## 使用要求

读取题目时应同时处理 Markdown 图片；读图模型需要访问 `images/` 中的相对路径。自动阅卷时，填空题应结合本题的 `blank_count` 与 `answer_slots` 处理，不能把多空题顶层 `answers` 误当成一组可替换答案。

人工复核并补齐答案槽的 6 道题为：`M000937`、`M001005`、`M001041`、`M001054`、`M001110`、`M001192`。
