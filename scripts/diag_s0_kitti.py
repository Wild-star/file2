#!/usr/bin/env python3
"""S0：同一套 KITTI 2015 训练划分，像素加权指标 + 预测视差梯度分层。"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from algorithms.waft import WAFT
from bridgedepth.config import get_cfg
from bridgedepth.utils.frame_utils import readDispKITTI

KITTI = ROOT / "datasets/KITTI/2015/training"
OUT_DIR = ROOT / "runs/eval/s0"
PRED_GRAD_THR = 1.0

JOBS = [
    ("official", ROOT / "configs/SynLarge/DAv2S-4-ctrl-v12.yaml", ROOT / "ckpts/official/SynLarge/DAv2S-4.pth"),
    ("v12", ROOT / "configs/SynLarge/DAv2S-4-ctrl-v12.yaml", ROOT / "ckpts/SynLarge/DAv2S-4-ctrl-v12/42/step_040000.pth"),
    ("r1_20k", ROOT / "configs/SynLarge/DAv2S-4-cover-r1.yaml", ROOT / "ckpts/SynLarge/DAv2S-4-cover-r1/42/step_020000.pth"),
    ("r1_40k", ROOT / "configs/SynLarge/DAv2S-4-cover-r1.yaml", ROOT / "ckpts/SynLarge/DAv2S-4-cover-r1/42/step_040000.pth"),
    ("stitch_40k", ROOT / "configs/SynLarge/DAv3S-4-stitch.yaml", ROOT / "ckpts/SynLarge/DAv3S-4-stitch/42/step_040000.pth"),
    ("scratch_370k", ROOT / "configs/SynLarge/DAv3S-4-scratch.yaml", ROOT / "ckpts/SynLarge/DAv3S-4-scratch/42/step_370000.pth"),
    ("scratch_400k", ROOT / "configs/SynLarge/DAv3S-4-scratch.yaml", ROOT / "ckpts/SynLarge/DAv3S-4-scratch/42/step_400000.pth"),
]


def load_model(cfg_path, ckpt_path, device):
    cfg = get_cfg()
    cfg.merge_from_file(str(cfg_path))
    cfg.defrost()
    cfg.WAFT.SCALE_FIELD = False
    cfg.freeze()
    model = WAFT(cfg).to(device).eval()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(weights, strict=False)
    print(f"load {ckpt_path.name} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model


def predict(model, img1, img2, device):
    sample = {
        "img1": torch.as_tensor(img1).float().permute(2, 0, 1)[None].to(device),
        "img2": torch.as_tensor(img2).float().permute(2, 0, 1)[None].to(device),
    }
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(sample)
    return out["disp_pred"].detach().float().cpu().numpy().squeeze()


def pred_edge(pred, valid):
    gx = cv2.Sobel(pred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(pred, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return (mag > PRED_GRAD_THR) & valid, mag


def empty():
    return {
        "n": 0,
        "epe": 0.0,
        "d1": 0,
        "bad3": 0,
        "edge_n": 0,
        "edge_bad3": 0,
        "flat_n": 0,
        "flat_bad3": 0,
        "vs_official_extra": 0,
        "vs_official_extra_edge": 0,
        "vs_official_extra_flat": 0,
        "vs_v12_extra": 0,
    }


def add(bag, pred, gt, valid, official=None, v12=None):
    err = np.abs(pred - gt)
    ok = valid & np.isfinite(err) & np.isfinite(gt)
    e = err[ok]
    g = gt[ok]
    bag["n"] += int(ok.sum())
    bag["epe"] += float(e.sum())
    bad = ok & (err > 3)
    d1 = bad & (err / np.maximum(gt, 1e-6) > 0.05)
    bag["bad3"] += int(bad.sum())
    bag["d1"] += int(d1.sum())
    edge, _ = pred_edge(pred, ok)
    flat = ok & ~edge
    bag["edge_n"] += int(edge.sum())
    bag["flat_n"] += int(flat.sum())
    bag["edge_bad3"] += int((bad & edge).sum())
    bag["flat_bad3"] += int((bad & flat).sum())
    if official is not None:
        extra = bad & ~(np.abs(official - gt) > 3) & ok
        bag["vs_official_extra"] += int(extra.sum())
        bag["vs_official_extra_edge"] += int((extra & edge).sum())
        bag["vs_official_extra_flat"] += int((extra & flat).sum())
    if v12 is not None:
        extra = bad & ~(np.abs(v12 - gt) > 3) & ok
        bag["vs_v12_extra"] += int(extra.sum())


def finish(bag):
    n = max(bag["n"], 1)
    en = max(bag["edge_n"], 1)
    fn = max(bag["flat_n"], 1)
    return {
        "pixels": bag["n"],
        "epe": bag["epe"] / n,
        "d1": 100.0 * bag["d1"] / n,
        "bad3": 100.0 * bag["bad3"] / n,
        "edge_pixel_share": bag["edge_n"] / n,
        "edge_bad3": 100.0 * bag["edge_bad3"] / en,
        "flat_bad3": 100.0 * bag["flat_bad3"] / fn,
        "edge_share_of_bad3": bag["edge_bad3"] / max(bag["bad3"], 1),
        "vs_official_extra": bag["vs_official_extra"],
        "vs_official_extra_edge_share": bag["vs_official_extra_edge"] / max(bag["vs_official_extra"], 1),
        "vs_official_extra_flat_share": bag["vs_official_extra_flat"] / max(bag["vs_official_extra"], 1),
        "vs_v12_extra": bag["vs_v12_extra"],
    }


def run_shard(shard, shards):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = sorted(p.name for p in (KITTI / "image_2").glob("*_10.png"))
    ids = ids[shard::shards]
    print(f"shard={shard}/{shards} images={len(ids)} device={device}", flush=True)
    bags = {name: empty() for name, _, _ in JOBS}
    cache = {"official": {}, "v12": {}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, cfg_path, ckpt in JOBS:
        if not ckpt.exists():
            print(f"skip missing {ckpt}", flush=True)
            continue
        model = load_model(cfg_path, ckpt, device)
        for i, stem in enumerate(ids):
            left = cv2.cvtColor(cv2.imread(str(KITTI / "image_2" / stem)), cv2.COLOR_BGR2RGB)
            right = cv2.cvtColor(cv2.imread(str(KITTI / "image_3" / stem)), cv2.COLOR_BGR2RGB)
            gt, valid = readDispKITTI(str(KITTI / "disp_occ_0" / stem))
            valid = valid & np.isfinite(gt)
            pred = predict(model, left, right, device)
            if pred.shape != gt.shape:
                raise SystemExit(f"shape {stem} {pred.shape} vs {gt.shape}")
            if name == "official":
                cache["official"][stem] = pred.astype(np.float16)
            if name == "v12":
                cache["v12"][stem] = pred.astype(np.float16)
            off = cache["official"].get(stem)
            v12 = cache["v12"].get(stem)
            add(
                bags[name],
                pred.astype(np.float32),
                gt.astype(np.float32),
                valid,
                official=None if off is None else off.astype(np.float32),
                v12=None if v12 is None else v12.astype(np.float32),
            )
            if (i + 1) % 10 == 0:
                print(f"{name} shard{shard} {i + 1}/{len(ids)}", flush=True)
        del model
        torch.cuda.empty_cache()

    out = OUT_DIR / f"shard_{shard}.json"
    payload = {k: finish(v) if v["n"] else {"error": "empty"} for k, v in bags.items()}
    payload["_meta"] = {"shard": shard, "shards": shards, "images": len(ids)}
    out.write_text(json.dumps(payload, indent=2))
    print("wrote", out, flush=True)


def merge(shards):
    acc = {}
    for i in range(shards):
        path = OUT_DIR / f"shard_{i}.json"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        data = json.loads(path.read_text())
        for name, row in data.items():
            if name.startswith("_"):
                continue
            if "error" in row:
                continue
            bag = acc.setdefault(name, empty())
            bag["n"] += int(row["pixels"])
            bag["epe"] += float(row["epe"]) * int(row["pixels"])
            bag["d1"] += int(round(row["d1"] / 100.0 * row["pixels"]))
            bag["bad3"] += int(round(row["bad3"] / 100.0 * row["pixels"]))
            edge_n = int(round(row["edge_pixel_share"] * row["pixels"]))
            bag["edge_n"] += edge_n
            bag["flat_n"] += int(row["pixels"]) - edge_n
            bag["edge_bad3"] += int(round(row["edge_bad3"] / 100.0 * max(edge_n, 1)))
            bag["flat_bad3"] += int(round(row["flat_bad3"] / 100.0 * max(int(row["pixels"]) - edge_n, 1)))
            bag["vs_official_extra"] += int(row["vs_official_extra"])
            bag["vs_official_extra_edge"] += int(round(row["vs_official_extra_edge_share"] * max(row["vs_official_extra"], 1)))
            bag["vs_official_extra_flat"] += int(round(row["vs_official_extra_flat_share"] * max(row["vs_official_extra"], 1)))
            bag["vs_v12_extra"] += int(row["vs_v12_extra"])
    report = {k: finish(v) for k, v in acc.items()}
    out = OUT_DIR / "kitti.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    print("wrote", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=None)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(args.shards)
        return
    if args.shard is None:
        raise SystemExit("pass --shard or --merge")
    run_shard(args.shard, args.shards)


if __name__ == "__main__":
    main()
