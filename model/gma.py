"""Global Motion Aggregation (Jiang et al., ICCV 2021).

Attention weights come from left-view appearance; values are motion
features. Computed on a pooled grid (GMA/RAFT 1/8 scale), then
upsampled. The last 1x1 is zero-init so the residual is identity.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class GlobalMotionAggregation(nn.Module):
    def __init__(self, dim, heads=4, pool=4):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.pool = int(pool)
        self.scale = (dim // heads) ** -0.5
        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.k = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.v = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def _split(self, x):
        return rearrange(x, "b (nh d) h w -> b nh (h w) d", nh=self.heads)

    def forward(self, context, motion):
        """context: left appearance (B,C,H,W); motion: delta hidden (B,C,H,W)."""
        if context.shape[-2:] != motion.shape[-2:]:
            context = F.interpolate(
                context, size=motion.shape[-2:], mode="bilinear", align_corners=True
            )
        b, _, h, w = motion.shape
        ctx = F.avg_pool2d(context, self.pool, self.pool)
        mot = F.avg_pool2d(motion, self.pool, self.pool)
        ph, pw = ctx.shape[-2:]
        q = self._split(self.q(ctx))
        k = self._split(self.k(ctx))
        v = self._split(self.v(mot))
        attn = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
        attn = torch.softmax(attn, dim=-1).to(dtype=v.dtype)
        out = torch.matmul(attn, v)
        out = rearrange(out, "b nh (h w) d -> b (nh d) h w", h=ph, w=pw)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=True)
        return motion + self.proj(out)
