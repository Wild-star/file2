# -*- coding: utf-8 -*-
"""分类步极线轻量代价体：只建一次、不进迭代。

与 fusion-v3/v4 的差别：体积不绑当前视差，不送进 delta_proj。
与 WAVE GWCE 的差别：不进入更新器。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def shift_right_by_disp(feat, d):
    """feat[..., x] <- feat[..., x-d]（与 disp_warp 同几何）。"""
    if d <= 0:
        return feat
    return F.pad(feat, (d, 0, 0, 0))[..., : feat.shape[-1]]


def epipolar_cosine_volume(f1, f2, num_disp):
    """(B,C,H,W) → (B,D,H,W) 逐视差通道归一化点积。无 3D 卷积。"""
    f1n = F.normalize(f1.float(), dim=1)
    f2n = F.normalize(f2.float(), dim=1)
    costs = []
    for d in range(num_disp):
        fr = shift_right_by_disp(f2n, d)
        costs.append((f1n * fr).sum(dim=1, keepdim=True))
    return torch.cat(costs, dim=1)


def local_zncc_prepare(img, k=7):
    """RGB/灰度做局部零均值单位方差，再沿极线做余弦 ≈ 窗口 ZNCC。"""
    gray = img.mean(dim=1, keepdim=True) if img.shape[1] != 1 else img
    pad = k // 2
    mu = F.avg_pool2d(gray, k, stride=1, padding=pad)
    mu2 = F.avg_pool2d(gray * gray, k, stride=1, padding=pad)
    std = (mu2 - mu * mu).clamp_min(1e-6).sqrt()
    return (gray - mu) / std


def volume_gt_stats(cost, disp, valid, max_disp_px):
    """cost: (B,D,H,W)，disp/valid 同空间分辨率。"""
    _b, d_bins, _h, _w = cost.shape
    if disp.dim() == 4:
        disp_c = disp[:, 0]
    else:
        disp_c = disp
    if valid.dim() == 4:
        valid = valid[:, 0]
    disp_c = disp_c.clamp(min=0)
    valid = valid.bool() & (disp_c > 0) & (disp_c < 1e3)
    scale = (d_bins - 1) / max(float(max_disp_px), 1.0)
    gt_bin = (disp_c * scale).round().long().clamp(0, d_bins - 1)
    gt_cost = cost.gather(1, gt_bin.unsqueeze(1)).squeeze(1)
    better = (cost > gt_cost.unsqueeze(1)).float().sum(dim=1)
    rank_pct = better / max(d_bins - 1, 1)
    top1 = (cost.argmax(dim=1) == gt_bin).float()
    n = valid.float().sum().clamp_min(1.0)
    return {
        "top1": (top1 * valid.float()).sum().item() / n.item(),
        "rank_pct": (rank_pct * valid.float()).sum().item() / n.item(),
        "n_valid": int(valid.float().sum().item()),
    }


def align_volume_to_bins(vol, n_bins):
    """(B,D,H,W) 沿视差维线性重采样到 n_bins。"""
    b, d, h, w = vol.shape
    if d == n_bins:
        return vol
    x = vol.permute(0, 2, 3, 1).reshape(b * h * w, 1, d)
    x = F.interpolate(x, size=n_bins, mode="linear", align_corners=True)
    return x.reshape(b, h, w, n_bins).permute(0, 3, 1, 2)


def epipolar_group_volume(f1, f2, num_disp, groups):
    """MatchingBranch 上的分组极线相关，(B,C,H,W) → (B,D,H,W)。"""
    b, c, h, w = f1.shape
    g = int(groups)
    cg = c // g
    f1n = F.normalize(f1.reshape(b, g, cg, h, w), dim=2)
    costs = []
    for d in range(num_disp):
        fr = shift_right_by_disp(f2, d)
        frn = F.normalize(fr.reshape(b, g, cg, h, w), dim=2)
        costs.append((f1n * frn).sum(dim=2).mean(dim=1, keepdim=True))
    return torch.cat(costs, dim=1)


class InitEpipolarCost(nn.Module):
    """匹配特征上建一次 1D 相关，沿 d 轻聚合，零初始化投影到 prop_bins。"""

    def __init__(self, n_bins, d_samples=64, groups=8):
        super().__init__()
        self.n_bins = n_bins
        self.d_samples = d_samples
        self.groups = groups
        self.d_agg = nn.Conv1d(1, 1, kernel_size=5, padding=2)
        self.proj = nn.Conv2d(n_bins, n_bins, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, m1, m2):
        num_d = min(self.d_samples, max(8, m2.shape[-1] // 2))
        if self.groups > 1 and m1.shape[1] % self.groups == 0:
            vol = epipolar_group_volume(m1, m2, num_d, self.groups)
        else:
            vol = epipolar_cosine_volume(m1, m2, num_d)
        b, d, h, w = vol.shape
        agg = self.d_agg(vol.permute(0, 2, 3, 1).reshape(b * h * w, 1, d))
        agg = agg.reshape(b, h, w, d).permute(0, 3, 1, 2)
        logits = align_volume_to_bins(agg, self.n_bins)
        return self.proj(logits)


def _mean(xs):
    return sum(xs) / max(len(xs), 1)


def family_metrics(rows):
    """按 scene 配对 normal vs 其它 lighting，再按 lighting 族汇总。"""
    by = {}
    for r in rows:
        by.setdefault(r["scene"], {})[r["lighting"]] = r
    families = {}
    for _scene, m in by.items():
        if "normal" not in m:
            continue
        n = m["normal"]
        for lighting, e in m.items():
            if lighting == "normal":
                continue
            families.setdefault(lighting, []).append(
                {
                    "d_cos": n["dav2_cos"] - e["dav2_cos"],
                    "cos_n": n["dav2_cos"],
                    "cos_e": e["dav2_cos"],
                    "top1_n": n["dav2_top1"],
                    "top1_e": e["dav2_top1"],
                    "rank_n": n["dav2_rank_pct"],
                    "rank_e": e["dav2_rank_pct"],
                    "zncc_n": n["zncc_top1"],
                    "zncc_e": e["zncc_top1"],
                }
            )
    out = {}
    for lighting, items in families.items():
        d_cos = _mean([x["d_cos"] for x in items])
        top1_e = _mean([x["top1_e"] for x in items])
        rank_e = _mean([x["rank_e"] for x in items])
        zncc_e = _mean([x["zncc_e"] for x in items])
        warp_broken = d_cos >= 0.03
        peak_lives = (top1_e >= 0.20) or (rank_e <= 0.15)
        peak_dead = (top1_e < 0.10) and (rank_e > 0.30)
        out[lighting] = {
            "n": len(items),
            "d_cos": d_cos,
            "cos_n": _mean([x["cos_n"] for x in items]),
            "cos_e": _mean([x["cos_e"] for x in items]),
            "top1_n": _mean([x["top1_n"] for x in items]),
            "top1_e": top1_e,
            "rank_e": rank_e,
            "zncc_e": zncc_e,
            "warp_broken": warp_broken,
            "peak_lives": peak_lives,
            "peak_dead": peak_dead,
        }
    return out


def decide_gate(rows):
    fam = family_metrics(rows)
    # 全局增益 ≠ 空间变化光照。后者才接近 Classroom2E。
    global_gain = [k for k in ("E", "gain0.44", "gain0.25", "MotorcycleE") if k in fam]
    spatial = [k for k in ("L", "PianoL", "c2e_proxy") if k in fam]
    use = list(fam.keys())

    go_spatial = [k for k in spatial if fam[k]["warp_broken"] and fam[k]["peak_lives"] and fam[k]["n"] >= 2]
    go_hint = [k for k in spatial if fam[k]["warp_broken"] and fam[k]["peak_lives"] and fam[k]["n"] < 2]
    dead_f = [k for k in use if fam[k]["warp_broken"] and fam[k]["peak_dead"]]
    match_f = [
        k
        for k in use
        if fam[k]["warp_broken"] and fam[k]["peak_dead"] and fam[k]["zncc_e"] >= 0.20
    ]
    amb_spatial = [
        k
        for k in spatial
        if fam[k]["warp_broken"] and (not fam[k]["peak_lives"]) and (not fam[k]["peak_dead"])
    ]
    gain_unbroken = [k for k in global_gain if not fam[k]["warp_broken"]]

    if go_spatial:
        verdict = "GO"
        reason = (
            f"空间光照族 {go_spatial}：warp 余弦下降且极线相对峰仍在，分类步 1D 体值得短微调。"
        )
        next_action = "freeze_official_zeroinit_init_cost_short_finetune"
    elif match_f:
        verdict = "HOLD_NEED_MATCH_BRANCH"
        reason = f"族 {match_f}：DAv2 峰塌、ZNCC 峰还在。不要在 fmap 上建体。"
        next_action = "train_matching_branch_only_then_reprobe"
    elif dead_f:
        verdict = "NO_GO"
        reason = f"族 {dead_f}：特征域相对峰也塌，体积解不了这景光照，不要开训。"
        next_action = "stop_do_not_train_cost_volume"
    elif amb_spatial or go_hint:
        verdict = "HOLD"
        reason = (
            f"全局曝光族 {gain_unbroken} 打不坏 DAv2 warp；"
            f"空间光照 {amb_spatial or go_hint} 能打断 warp，但 1D 峰没有干净互补"
            f"{'（'+str(go_hint)+' 仅 n=1，不够开训）' if go_hint else ''}。"
            "禁止长训。"
        )
        next_action = "stop_do_not_train_cost_volume"
    elif gain_unbroken:
        verdict = "NO_GO_WRONG_PAIN"
        reason = (
            f"族 {gain_unbroken} 仍未打断 warp 余弦：当前代理打不中 Classroom2E 机制，禁止开训。"
        )
        next_action = "stop_do_not_train_cost_volume"
    else:
        verdict = "HOLD"
        reason = "信号含糊，禁止长训。"
        next_action = "stop_do_not_train_cost_volume"

    summary = {k: {ik: fam[k][ik] for ik in ("n", "d_cos", "cos_e", "top1_e", "rank_e", "warp_broken", "peak_lives", "peak_dead")} for k in fam}
    return {
        "verdict": verdict,
        "reason": reason,
        "next_action": next_action,
        "families": summary,
        "summary": summary,
    }
