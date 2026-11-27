"""ZoeDepth (Bhat et al., 2023) conditional log-binomial over classification bins.

Replaces a raw softmax mass with a unimodal binomial. A zero-init residual
gain keeps the existing softmax at step 0 (identity).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _log_binom(n, k, eps=1e-7):
    """Stirling log nCk; n,k broadcastable tensors."""
    n = n + eps
    k = k + eps
    return n * torch.log(n) - k * torch.log(k) - (n - k) * torch.log(n - k + eps)


class ConditionalLogBinomial(nn.Module):
    def __init__(self, in_dim, n_bins, t_min=0.5, t_max=50.0, p_eps=0.05):
        super().__init__()
        self.n_bins = n_bins
        self.t_min = t_min
        self.t_max = t_max
        self.p_eps = p_eps
        k = torch.arange(n_bins).float().view(1, n_bins, 1, 1)
        self.register_buffer("k_idx", k)
        self.register_buffer("n_minus_1", torch.tensor(float(n_bins - 1)))
        bottleneck = max(in_dim // 2, 32)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_dim, bottleneck, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(bottleneck, 2, kernel_size=1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.gain = nn.Parameter(torch.zeros(1))

    def log_binomial(self, p, t, eps=1e-4):
        n1 = self.n_minus_1
        k = self.k_idx
        y = _log_binom(n1, k) + k * torch.log(p + eps) + (n1 - k) * torch.log(1.0 - p + eps)
        return F.softmax(y / t.clamp(min=eps), dim=1)

    def mix(self, feat, softmax_prob):
        """softmax_prob: (B, n_bins, H, W). Returns same shape, identity at gain=0."""
        pt = self.mlp(feat)
        p = torch.sigmoid(pt[:, 0:1]) * (1.0 - 2 * self.p_eps) + self.p_eps
        t = self.t_min + torch.sigmoid(pt[:, 1:2]) * (self.t_max - self.t_min)
        lb = self.log_binomial(p, t)
        mixed = softmax_prob + self.gain * (lb - softmax_prob)
        mixed = mixed.clamp(min=0)
        return mixed / mixed.sum(dim=1, keepdim=True).clamp(min=1e-8)
