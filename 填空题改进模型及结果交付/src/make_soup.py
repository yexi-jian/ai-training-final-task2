"""Average several fine-tuned checkpoints (model soup) into one model dir."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="dir to copy config/tokenizer from")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ref = Path(args.reference)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    states = []
    for ck in args.checkpoints:
        ck = Path(ck)
        f = ck / "pytorch_model.bin"
        if not f.exists():
            f = ck / "model.safetensors"
        if f.suffix == ".safetensors":
            from safetensors.torch import load_file
            sd = load_file(str(f))
        else:
            sd = torch.load(str(f), map_location="cpu", weights_only=True)
        states.append(sd)
        print("loaded", ck, len(sd))
    keys = list(states[0].keys())
    for sd in states[1:]:
        assert set(sd.keys()) == set(keys), "state dict keys differ"
    soup = {}
    for k in keys:
        acc = None
        for sd in states:
            t = sd[k].float()
            acc = t if acc is None else acc + t
        soup[k] = (acc / len(states)).to(states[0][k].dtype)
    torch.save(soup, out / "pytorch_model.bin")
    for name in ["config.json", "spiece.model", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "generation_config.json"]:
        if (ref / name).exists():
            shutil.copy2(ref / name, out / name)
    print("wrote soup", out)


if __name__ == "__main__":
    main()
