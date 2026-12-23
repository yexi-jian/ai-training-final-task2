# -*- coding: utf-8 -*-
"""环境与数据到位情况检查；不加载模型，不联网。"""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    print("Python:", sys.version.replace("\n", " "))
    for name in ["torch", "transformers", "datasets", "sklearn", "pandas", "numpy", "tqdm"]:
        try:
            mod = importlib.import_module(name)
            print(f"{name}: {getattr(mod, '__version__', 'ok')}")
        except Exception as exc:
            print(f"{name}: MISSING ({exc})")
    try:
        import torch
        print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    except Exception as exc:
        print("CUDA: unavailable", exc)
    print("git:", shutil.which("git") or "NOT FOUND")
    for rel in ["data/choice/single_train.jsonl", "data/choice/multi_train.jsonl",
                "shixunceshi/mT5微调数据/test.json", "models/Qwen2.5-7B-Instruct/config.json",
                "models/Qwen3.5-9B/config.json"]:
        p = ROOT / rel
        print(f"{'OK' if p.exists() else 'MISSING'}  {rel}")


if __name__ == "__main__":
    main()
