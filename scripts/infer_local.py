#!/usr/bin/env python3
"""本机独立推理：左右图 -> 视差图。不依赖集群路径，不需要完整数据集。"""
import argparse
import os

import cv2
import numpy as np
import torch

from algorithms.waft import WAFT
from bridgedepth.config import get_cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--config-file", required=True)
    p.add_argument("--out", default="disp_vis.png")
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()

    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.freeze()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WAFT(cfg).to(device).eval()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(weights, strict=False)
    print(f"missing={len(missing)} unexpected={len(unexpected)}")

    img0 = cv2.cvtColor(cv2.imread(args.left), cv2.COLOR_BGR2RGB)
    img1 = cv2.cvtColor(cv2.imread(args.right), cv2.COLOR_BGR2RGB)
    if args.scale != 1.0:
        img0 = cv2.resize(img0, None, fx=args.scale, fy=args.scale)
        img1 = cv2.resize(img1, None, fx=args.scale, fy=args.scale)
    h, w = img0.shape[:2]
    sample = {
        "img1": torch.as_tensor(img0).float().permute(2, 0, 1)[None].to(device),
        "img2": torch.as_tensor(img1).float().permute(2, 0, 1)[None].to(device),
    }
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(sample)
    disp = out["disp_pred"].detach().float().cpu().numpy().reshape(h, w)
    vis = cv2.applyColorMap(cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_TURBO)
    side = np.concatenate([cv2.cvtColor(img0, cv2.COLOR_RGB2BGR), vis], axis=1)
    cv2.imwrite(args.out, side)
    np.save(os.path.splitext(args.out)[0] + ".npy", disp)
    print(f"wrote {args.out}  shape={disp.shape}  bf16={use_bf16}")


if __name__ == "__main__":
    main()
