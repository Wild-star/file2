"""Low-frequency scale/shift on a frozen mono shape, plus a bounded residual.

The mono map is aligned to the current disparity median and detached. S, T and
the high-frequency head are zero-initialized, so the correction is 0.
Scale, shift and the aligned depth are all passed through bounds so the
correction cannot overflow the way the unbounded exp(S) did in v13.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleField(nn.Module):
    def __init__(self, dim, bound=1.0, pool=8, scale_lim=0.5, shift_lim=16.0, r_max=400.0):
        super().__init__()
        self.bound = float(bound)
        self.pool = int(pool)
        self.scale_lim = float(scale_lim)
        self.shift_lim = float(shift_lim)
        self.r_max = float(r_max)
        self.low = nn.Conv2d(dim, 2, kernel_size=1)
        self.high = nn.Conv2d(dim, 1, kernel_size=1)
        nn.init.zeros_(self.low.weight)
        nn.init.zeros_(self.low.bias)
        nn.init.zeros_(self.high.weight)
        nn.init.zeros_(self.high.bias)

    def forward(self, net, rel_depth, disp):
        """rel_depth: (B,H,W) or (B,1,H,W), frozen. disp/net: half-resolution."""
        with torch.autocast(device_type=net.device.type, enabled=False):
            net = net.float()
            disp = disp.float()
            if rel_depth.dim() == 3:
                rel_depth = rel_depth.unsqueeze(1)
            rel_depth = rel_depth.float()
            r = F.interpolate(rel_depth, size=disp.shape[-2:], mode="bilinear", align_corners=True)
            r = r.clamp(min=0)
            b = r.shape[0]
            r_med = r.view(b, -1).median(dim=1).values.view(b, 1, 1, 1).clamp(min=1e-4)
            d_med = disp.detach().view(b, -1).median(dim=1).values.view(b, 1, 1, 1).abs().clamp(min=1e-4)
            r = (r / r_med * d_med).detach().clamp(0, self.r_max)

            low = F.avg_pool2d(net, self.pool, self.pool)
            st = self.low(low)
            st = F.interpolate(st, size=net.shape[-2:], mode="bilinear", align_corners=True)
            scale = self.scale_lim * torch.tanh(st[:, :1])
            shift = self.shift_lim * torch.tanh(st[:, 1:2])
            delta = self.bound * torch.tanh(self.high(net))
            return (torch.exp(scale) - 1) * r + shift + delta
