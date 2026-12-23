# -*- coding: utf-8 -*-
"""本地 4-bit Qwen 在文字题库 9996 条测试集上的基础评测。

严格使用 shixunceshi/mT5微调数据/test.json 的 prompt；测试答案只在最后评分，
不拼进模型输入。支持断点续跑、逐题原始输出保存和课程 textbench_eval 提交格式。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shixunceshi"))

from textbench_eval import TextBenchEvaluator  # noqa: E402


def load_model(model_dir: str, arch: str, device_map: str = "auto"):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

    quant_kwargs = dict(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    if arch == "image_text":
        quant_kwargs["llm_int8_enable_fp32_cpu_offload"] = True
    quant = BitsAndBytesConfig(**quant_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = dict(quantization_config=quant, device_map=({"": 0} if device_map == "cuda" else device_map), local_files_only=True, trust_remote_code=True)
    if arch == "image_text":
        kwargs["max_memory"] = {0: "7800MiB", "cpu": "24GiB"}
    cls = AutoModelForImageTextToText if arch == "image_text" else AutoModelForCausalLM
    model = cls.from_pretrained(model_dir, **kwargs)
    model.eval()
    return model, tokenizer


def render_prompt(tokenizer, prompt: str, disable_thinking: bool = False) -> str:
    messages = [{"role": "user", "content": prompt}]
    if getattr(tokenizer, "chat_template", None):
        kwargs = {"enable_thinking": False} if disable_thinking else {}
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--arch", choices=["causal", "image_text"], default="causal")
    ap.add_argument("--device-map", default="auto", help="auto 或 cuda（强制全部放 GPU）")
    ap.add_argument("--split", default="test")
    ap.add_argument("--raw-output", required=True)
    ap.add_argument("--output", default="")
    ap.add_argument("--max-input-tokens", type=int, default=2048)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--disable-thinking", action="store_true", help="Qwen3.5 等带 thinking 模板的模型关闭 thinking")
    ap.add_argument("--no-submit", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    bench = TextBenchEvaluator(split=args.split)
    records = bench.records[: args.limit] if args.limit else bench.records
    raw_path = Path(args.raw_output)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    done: dict[str, dict] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    todo = [r for r in records if r["id"] not in done]
    print(f"model={args.model_id} arch={args.arch} expected={len(records)} done={len(done)} todo={len(todo)}", flush=True)

    if todo:
        model, tokenizer = load_model(args.model_dir, args.arch, args.device_map)
        device = next(model.parameters()).device
        print(f"loaded on {device}, dtype={getattr(model, 'dtype', 'n/a')}", flush=True)
        t0 = time.time()
        for start in range(0, len(todo), args.batch_size):
            batch_recs = todo[start:start + args.batch_size]
            prompts = [render_prompt(tokenizer, rec["prompt"], args.disable_thinking) for rec in batch_recs]
            encoded = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input_tokens
            )
            actual_lens = encoded["attention_mask"].sum(dim=1).tolist()
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.inference_mode():
                out = model.generate(
                    **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            generated = out[:, encoded["input_ids"].shape[1]:]
            for j, rec in enumerate(batch_recs):
                text = tokenizer.decode(generated[j], skip_special_tokens=True).strip()
                pred, status = bench.parse_output(text)
                row = {
                    "id": rec["id"], "prediction": pred, "status": status, "raw": text,
                    "input_tokens": int(actual_lens[j]), "truncated": bool(actual_lens[j] >= args.max_input_tokens),
                }
                with open(raw_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                done[rec["id"]] = row
            n = start + len(batch_recs)
            if n % args.log_every < len(batch_recs) or n == len(todo):
                elapsed = time.time() - t0
                print(f"[{n}/{len(todo)}] last={batch_recs[-1]['id']} elapsed={elapsed:.0f}s avg={elapsed / max(1, n):.2f}s", flush=True)
            del out, generated
        del model
        torch.cuda.empty_cache()

    if args.no_submit:
        print("no-submit: raw predictions saved", raw_path)
        return

    raw_predictions = []
    for rec in records:
        row = done.get(rec["id"])
        raw_predictions.append({
            "id": rec["id"], "prediction": row["prediction"] if row else None,
            "status": row["status"] if row else "not_attempted",
        })
    submission = bench.build_submission(
        raw_predictions,
        model_id=args.model_id,
        model_version="local-4bit",
        run_id="run-01",
        config={
            "prompt": "shixunceshi/mT5微调数据/test.json as-is",
            "decoding": "greedy",
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
            "quantization": "bitsandbytes NF4 4-bit",
        },
    )
    result_path = Path(args.output or f"Predictions_{args.model_id}_test.json")
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(submission, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", result_path)
    print(json.dumps(submission["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
