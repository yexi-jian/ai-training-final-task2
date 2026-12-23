# -*- coding: utf-8 -*-
"""训练文字题库 BERT 选择题基线（单选 / 多选分开训练）。

单选：AutoModelForMultipleChoice + softmax + CrossEntropy，报 Accuracy。
多选：同一编码器 + 多标签 sigmoid + BCE，报集合完全匹配 Exact Match。
不做模型改进、对比或消融。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.choice_data import load_choice_examples  # noqa: E402
from src.choice_model import ChoiceDataset, evaluate, load_model_and_tokenizer, make_collate, set_seed  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def predict_to_file(model, examples, device, max_length, max_options, task, threshold, path, batch_size=16):
    tokenizer = model._tokenizer_for_prediction
    loader = DataLoader(ChoiceDataset(examples, tokenizer, max_length, max_options, task), batch_size=batch_size,
                        shuffle=False, collate_fn=make_collate())
    out = evaluate(model, loader, device, task=task, threshold=threshold)
    labels = out["labels"]
    logits = out["logits"]
    masks = out["masks"]
    with open(path, "w", encoding="utf-8") as fh:
        for i, ex in enumerate(examples):
            if task == "single":
                gold_idx = int(labels[i])
                pred_idx = int(out["pred_idx"][i])
                gold = [LETTERS[gold_idx]]
                pred = [LETTERS[pred_idx]]
                probs = out["probs"][i].tolist()
                rec = {
                    "id": ex["id"], "question": ex["question"], "options": ex["options"],
                    "gold": gold, "pred": pred, "pred_index": pred_idx,
                    "correct": int(pred == gold), "probs": [round(x, 6) for x in probs],
                }
            else:
                gold_idx = [j for j, v in enumerate(labels[i].tolist()) if v >= 0.5]
                pred_idx = [j for j, v in enumerate(out["pred_idx"][i].tolist()) if v]
                gold = [LETTERS[j] for j in gold_idx]
                pred = [LETTERS[j] for j in pred_idx]
                probs = out["probs"][i].tolist()
                rec = {
                    "id": ex["id"], "question": ex["question"], "options": ex["options"],
                    "gold": gold, "pred": pred, "correct": int(set(gold) == set(pred)),
                    "probs": [round(x, 6) for x in probs],
                }
            if ex.get("subject") is not None:
                rec["subject"] = ex.get("subject")
            if ex.get("school_stage") is not None:
                rec["school_stage"] = ex.get("school_stage")
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-file", default=None)
    ap.add_argument("--dev-file", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--max-options", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    task = cfg.get("task", "single")
    if task not in ("single", "multi"):
        raise SystemExit(f"未知 task：{task}")
    train_file = Path(args.train_file or cfg["train_file"])
    dev_file = Path(args.dev_file or cfg["dev_file"])
    model_path = args.model or cfg["model_name_or_path"]
    local_only = bool(cfg.get("local_files_only", False))
    output_dir = Path(args.output_dir or cfg["output_dir"])
    epochs = args.epochs or cfg.get("epochs", 3)
    batch_size = args.batch_size or cfg.get("batch_size", 16)
    lr = args.learning_rate or cfg.get("learning_rate", 2e-5)
    max_length = args.max_length or cfg.get("max_length", 384)
    max_options = args.max_options or cfg.get("max_options", 5)
    threshold = args.threshold if args.threshold is not None else cfg.get("threshold", 0.5)
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)
    set_seed(seed)

    if not train_file.exists() or not dev_file.exists():
        raise SystemExit(f"找不到数据：{train_file} 或 {dev_file}；先运行 prepare_textbench_choice.py")

    train_examples = load_choice_examples(train_file)
    dev_examples = load_choice_examples(dev_file)
    if not train_examples or not dev_examples:
        raise SystemExit("训练/验证集为空")
    if task == "multi":
        # 多选标签来自 answer_indices；load_choice_examples 应保留它
        for ex in train_examples + dev_examples:
            if "answer_indices" not in ex:
                raise SystemExit(f"{ex['id']}: 缺少 answer_indices")
            ex["label"] = [1 if i in ex["answer_indices"] else 0 for i in range(len(ex["options"]))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model_and_tokenizer(model_path, local_files_only=local_only)
    model.to(device)
    model._tokenizer_for_prediction = tokenizer
    train_dataset = ChoiceDataset(train_examples, tokenizer, max_length, max_options, task)
    dev_dataset = ChoiceDataset(dev_examples, tokenizer, max_length, max_options, task)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=make_collate(),
                              num_workers=args.num_workers)
    dev_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, collate_fn=make_collate(),
                            num_workers=args.num_workers)

    total_steps = max(1, len(train_loader) * epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    if task == "single":
        loss_fn = torch.nn.CrossEntropyLoss()
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    best_acc = -1.0
    history = []
    output_dir.mkdir(parents=True, exist_ok=True)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(f"task={task} device={device} train={len(train_examples)} dev={len(dev_examples)} " f"model={model_path} max_options={max_options}")
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            option_mask = batch.pop("option_mask")
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
                if task == "single":
                    logits = logits.masked_fill(~option_mask, -1e4)
                    loss = loss_fn(logits, labels)
                else:
                    loss_mat = loss_fn(logits, labels) * option_mask.float()
                    loss = loss_mat.sum() / option_mask.float().sum().clamp_min(1.0)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            if step % 20 == 0:
                print(f"epoch {epoch}/{epochs} step {step}/{len(train_loader)} loss={total_loss / step:.4f}")

        dev_out = evaluate(model, dev_loader, device, task=task, threshold=threshold)
        acc = dev_out["accuracy"]
        history.append({"epoch": epoch, "train_loss": total_loss / max(1, len(train_loader)), "dev_accuracy": acc})
        print(f"epoch {epoch}/{epochs} dev_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), output_dir / "best.pt")
            tokenizer.save_pretrained(output_dir)
            (output_dir / "best_metrics.json").write_text(
                json.dumps({"epoch": epoch, "dev_accuracy": acc}, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics = {
        "task": task, "model": model_path, "seed": seed, "epochs": epochs, "batch_size": batch_size,
        "learning_rate": lr, "max_length": max_length, "max_options": max_options, "threshold": threshold,
        "best_dev_accuracy": best_acc, "history": history, "elapsed_seconds": round(time.time() - t0, 1),
    }
    (output_dir / "train_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成，最佳 dev_acc={best_acc:.4f}，输出：{output_dir}")


if __name__ == "__main__":
    main()
