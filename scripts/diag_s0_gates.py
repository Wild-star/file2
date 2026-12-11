#!/usr/bin/env python3
"""读缝合门控 α/β，不建模型、不占 GPU。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

OUT = ROOT / "runs/eval/s0/gates.json"
KEYS = ("beta", "alpha", "color_scale")

JOBS = [
    ("scratch_370k", ROOT / "ckpts/SynLarge/DAv3S-4-scratch/42/step_370000.pth"),
    ("scratch_400k", ROOT / "ckpts/SynLarge/DAv3S-4-scratch/42/step_400000.pth"),
    ("stitch_40k", ROOT / "ckpts/SynLarge/DAv3S-4-stitch/42/step_040000.pth"),
]


def dump_ckpt(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    rows = {}
    for k, v in sd.items():
        name = k.rsplit(".", 1)[-1]
        if name not in KEYS:
            continue
        t = v.detach().float().flatten()
        rows[k] = {
            "value": [float(x) for x in t.tolist()[:8]],
            "absmax": float(t.abs().max()),
        }
    return rows


def main():
    report = {}
    for name, path in JOBS:
        if not path.exists():
            report[name] = {"error": f"missing {path}"}
            continue
        rows = dump_ckpt(path)
        report[name] = rows
        print(name, json.dumps(rows, ensure_ascii=False), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
