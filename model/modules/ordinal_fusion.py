"""M1：8×8 窗序关系对齐。不写输出残差；只产两个通道给 delta_proj。

通道 0：把单目相对深度按窗内最小二乘贴到当前视差的 rhat = a r + b
通道 1：单目序与视差序不一致的比例

新增的 delta_proj 输入列必须零初始化，第 0 步与无 M1 逐位等价。
在 bf16 下这一段用 fp32。
"""
import torch
import torch.nn.functional as F


def ordinal_align(rel, disp, k=8):
    """rel / disp: (B, 1, H, W) → rhat, inconsist, agree 同形状。"""
    if rel.shape[-2:] != disp.shape[-2:]:
        rel = F.interpolate(rel, size=disp.shape[-2:], mode="bilinear", align_corners=True)
    b, _, h, w = disp.shape
    pad_l = k // 2 - 1
    pad_r = k // 2
    rel_p = F.pad(rel, (pad_l, pad_r, pad_l, pad_r), mode="replicate")
    disp_p = F.pad(disp, (pad_l, pad_r, pad_l, pad_r), mode="replicate")
    r_unf = F.unfold(rel_p, kernel_size=k)
    d_unf = F.unfold(disp_p, kernel_size=k)
    r_c = rel.reshape(b, 1, h * w)
    d_c = disp.reshape(b, 1, h * w)
    o_r = r_unf > r_c
    o_d = d_unf > d_c
    agree = (o_r == o_d).float().mean(dim=1, keepdim=True).reshape(b, 1, h, w)
    inconsist = 1.0 - agree
    r_mean = r_unf.mean(dim=1, keepdim=True)
    d_mean = d_unf.mean(dim=1, keepdim=True)
    r_var = ((r_unf - r_mean) ** 2).mean(dim=1, keepdim=True).clamp_min(1e-6)
    cov = ((r_unf - r_mean) * (d_unf - d_mean)).mean(dim=1, keepdim=True)
    a = cov / r_var
    b_term = d_mean - a * r_mean
    rhat = (a * r_c + b_term).reshape(b, 1, h, w)
    return rhat, inconsist, agree


def m1_channels(mono_depth, disp, k=8):
    """单目深度 → 与视差同方向的相对量（近大），再对齐。"""
    rel = 1.0 / (mono_depth.clamp(min=0) + 1e-3)
    if rel.dim() == 3:
        rel = rel.unsqueeze(1)
    if disp.dim() == 3:
        disp = disp.unsqueeze(1)
    device_type = "cuda" if disp.is_cuda else "cpu"
    with torch.autocast(device_type=device_type, enabled=False):
        rhat, inconsist, agree = ordinal_align(rel.float(), disp.float(), k=k)
    return rhat.to(dtype=disp.dtype), inconsist.to(dtype=disp.dtype), agree.to(dtype=disp.dtype)
