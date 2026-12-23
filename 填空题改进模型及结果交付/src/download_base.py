"""Download the mT5-base-zh base weights from ModelScope (needed for from-base ablations)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

MODEL = "iic/nlp_mt5_zero-shot-augment_chinese-base"
FILES = ["config.json", "pytorch_model.bin", "spiece.model", "special_tokens_map.json", "tokenizer_config.json"]
OUT = Path(__file__).resolve().parents[1] / "models" / "pretrained" / "mt5-base-zh"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        url = f"https://www.modelscope.cn/api/v1/models/{MODEL}/repo?Revision=master&FilePath={name}"
        head = requests.head(url, allow_redirects=True, timeout=30)
        expected = int(head.headers.get("Content-Length", 0))
        if target.exists() and expected and target.stat().st_size == expected:
            print(f"[skip] {name} exists ({expected} bytes)", flush=True)
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        t0 = time.time()
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length", 0)) or expected
            done = 0
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        done += len(chunk)
                        if done % (64 * 1024 * 1024) < 1024 * 1024:
                            dt = time.time() - t0
                            print(f"[progress] {name} {done/1e6:.1f}/{total/1e6:.1f} MB ({done/1e6/max(dt,0.01):.1f} MB/s)", flush=True)
        tmp.replace(target)
        print(f"[done] {name} {target.stat().st_size} bytes in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
