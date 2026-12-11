import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from model.utils import disp_warp


class DetailStem(nn.Module):
    """左图细节主干。1× 为 16 通道，1/2 为 24 通道。只被零初始化分支使用。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 24, 3, stride=2, padding=1)

    def forward(self, image):
        s1 = F.gelu(self.conv1(image))
        s2 = F.gelu(self.conv2(s1))
        return s1, s2


class AffinityMask(nn.Module):
    """3×3 亲和性，加到原凸上采样 mask 上。beta=0 时增量为 0。"""

    def __init__(self, net_ch=48, stem_ch=16, s2_ch=24, dim=16):
        super().__init__()
        self.dim = dim
        self.phi = nn.ModuleList([nn.Conv2d(stem_ch, dim, 1) for _ in range(4)])
        self.psi = nn.Conv2d(net_ch + s2_ch, dim, 1)
        self.beta = nn.Parameter(torch.zeros(1))

    def forward(self, net, s1, s2):
        b, _, h, w = net.shape
        if s1.shape[-2:] != (h * 2, w * 2):
            s1 = F.interpolate(s1, size=(h * 2, w * 2), mode="bilinear", align_corners=True)
        if s2.shape[-2:] != (h, w):
            s2 = F.interpolate(s2, size=(h, w), mode="bilinear", align_corners=True)
        sub = rearrange(s1, "b c (hh sy) (ww sx) -> b (sy sx) c hh ww", sy=2, sx=2)
        query = torch.stack([conv(sub[:, i]) for i, conv in enumerate(self.phi)], dim=1)
        key = self.psi(torch.cat([net, s2], dim=1))
        key = F.unfold(key, kernel_size=3, padding=1)
        key = key.view(b, self.dim, 9, h, w)
        affinity = torch.einsum("bsdhw,bdkhw->bkshw", query.float(), key.float())
        affinity = affinity.reshape(b, 36, h, w) / math.sqrt(self.dim)
        return torch.tanh(self.beta) * affinity.to(dtype=net.dtype)


class SnapSelect(nn.Module):
    """末次 1× 的 3×3 选择。alpha=0 且残差头为零时，输出与输入视差相同。"""

    def __init__(self, stem_ch=16, rho=0.5):
        super().__init__()
        in_ch = stem_ch + 3 + 4
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GELU(),
        )
        self.edge = nn.Conv2d(24, 1, 1)
        self.gate = nn.Conv2d(24, 1, 1)
        self.sel = nn.Conv2d(24, 9, 1)
        self.residual = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.color_scale = nn.Parameter(torch.zeros(1))
        self.rho = rho

    def forward(self, disp, s1, image_left, image_right, info):
        if s1.shape[-2:] != disp.shape[-2:]:
            s1 = F.interpolate(s1, size=disp.shape[-2:], mode="bilinear", align_corners=True)
        photo = (image_left - disp_warp(image_right, disp, padding_mode="border")).abs().mean(1, keepdim=True)
        z = (info[:, 1:2] - info[:, 0:1]) / 10
        z = z.clamp(-2, 3)
        log_b = info[:, 2:3]
        gx = F.pad(disp[:, :, :, 1:] - disp[:, :, :, :-1], (0, 1, 0, 0))
        gy = F.pad(disp[:, :, 1:, :] - disp[:, :, :-1, :], (0, 0, 0, 1))
        grad = torch.sqrt(gx * gx + gy * gy + 1e-6)
        feat = torch.cat([s1, image_left, photo, z, log_b, grad], dim=1)
        hidden = self.body(feat)
        edge = torch.sigmoid(self.edge(hidden))
        gate = torch.sigmoid(self.gate(hidden))
        gain = torch.tanh(self.alpha) * gate * edge

        disp_pad = F.pad(disp, (1, 1, 1, 1), mode="replicate")
        disp_nb = F.unfold(disp_pad, kernel_size=3).view(disp.shape[0], 9, disp.shape[2], disp.shape[3])
        color_pad = F.pad(image_left, (1, 1, 1, 1), mode="replicate")
        color_nb = F.unfold(color_pad, kernel_size=3).view(disp.shape[0], 3, 9, disp.shape[2], disp.shape[3])
        color_dist = (color_nb - image_left.unsqueeze(2)).square().sum(1)
        logits = self.sel(hidden) + F.softplus(self.color_scale) * (-color_dist)
        weight = torch.softmax(logits.float(), dim=1).to(dtype=disp.dtype)
        chosen = (weight * disp_nb).sum(1, keepdim=True)
        residual = self.rho * torch.tanh(self.residual(hidden))
        out = disp + gain * (chosen - disp) + residual
        return out, edge, gain
