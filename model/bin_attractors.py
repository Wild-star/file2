"""ZoeDepth-style inverse attractors on AdaBins centers.

At init, gain=0 so refined centers == input centers (identity).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class InverseAttractors(nn.Module):
    def __init__(self, in_dim, n_attractors=16, alpha=300.0, gamma=2.0, spatial=8):
        super().__init__()
        self.n_attractors = n_attractors
        self.alpha = alpha
        self.gamma = gamma
        self.pool = nn.AdaptiveAvgPool2d((spatial, spatial))
        self.proj = nn.Conv2d(in_dim, 128, kernel_size=1)
        self.head = nn.Linear(128, n_attractors)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.gain = nn.Parameter(torch.zeros(1))

    def refine(self, centers01, feat):
        """centers01: (B, n_bins, 1, 1) in [0, 1] → same shape."""
        x = self.proj(self.pool(feat)).mean(dim=(2, 3))
        attractors = torch.sigmoid(self.head(x))
        c = centers01.flatten(2).squeeze(-1)
        diff = attractors.unsqueeze(1) - c.unsqueeze(2)
        w = 1.0 / (1.0 + self.alpha * diff.abs().pow(self.gamma))
        dx = (diff * w).mean(dim=-1)
        c_new = (c + self.gain * dx).clamp(0.0, 1.0)
        return c_new.view_as(centers01)
