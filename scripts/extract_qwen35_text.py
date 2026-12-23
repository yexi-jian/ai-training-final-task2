# -*- coding: utf-8 -*-
"""从 Qwen3.5-9B 多模态权重中抽取纯文本 Qwen3_5ForCausalLM 权重。

只保留 lm_head.weight 和 model.language_model.*，把键名映射为 model.*；
视觉塔/mtp 权重不写入，供 8GB 显存做文字基础评测评测。
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

SRC = Path(__file__).resolve().parents[1] / "models" / "Qwen3.5-9B"
DST = Path(__file__).resolve().parents[1] / "models" / "Qwen3.5-9B-text"


def main():
    DST.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((SRC / "config.json").read_text(encoding="utf-8"))
    index = json.loads((SRC / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index["weight_map"]
    by_shard = {}
    for key, shard in weight_map.items():
        by_shard.setdefault(shard, []).append(key)

    new_map = {}
    total = 0
    for n, (shard, keys) in enumerate(sorted(by_shard.items()), 1):
        keep = [k for k in keys if k == "lm_head.weight" or k.startswith("model.language_model.")]
        if not keep:
            continue
        sd = load_file(str(SRC / shard), device="cpu")
        out = {}
        for k in keep:
            if k == "lm_head.weight":
                out[k] = sd[k]
            else:
                out["model." + k[len("model.language_model."):]] = sd[k]
            new_map[out_key(k)] = f"model-{n:05d}-of-00004.safetensors"
            total += sd[k].numel() * sd[k].element_size()
        save_file(out, str(DST / f"model-{n:05d}-of-00004.safetensors"), metadata={"format": "pt"})
        print("wrote", n, shard, len(out), flush=True)

    text_cfg = dict(cfg["text_config"])
    text_cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    text_cfg["model_type"] = "qwen3_5_text"
    text_cfg["transformers_version"] = cfg.get("transformers_version")
    (DST / "config.json").write_text(json.dumps(text_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (DST / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": new_map}, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ["tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "chat_template.jinja",
                 "generation_config.json", "configuration.json"]:
        src = SRC / name
        if src.exists():
            shutil.copy2(src, DST / name)
    print("done", DST, "keys", len(new_map), "GB", round(total / 1e9, 2))


def out_key(k: str) -> str:
    return k if k == "lm_head.weight" else "model." + k[len("model.language_model."):]


if __name__ == "__main__":
    main()
