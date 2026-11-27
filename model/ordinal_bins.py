"""DORN-style ordinal survival on classification bins.

P(y > k) from n_bins-1 sigmoids; mass is the discrete difference.
Zero-init residual gain keeps the existing softmax at step 0.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class OrdinalBinMix(nn.Module):
    def __init__(self, in_dim, n_bins):
        super().__init__()
        self.n_bins = n_bins
        self.head = nn.Conv2d(in_dim, n_bins - 1, kernel_size=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.gain = nn.Parameter(torch.zeros(1))

    def mix(self, feat, softmax_prob):
        surv = torch.sigmoid(self.head(feat))
        ones = torch.ones_like(surv[:, :1])
        zeros = torch.zeros_like(surv[:, :1])
        bounds = torch.cat([ones, surv, zeros], dim=1)
        ordinal = (bounds[:, :-1] - bounds[:, 1:]).clamp(min=0)
        mixed = softmax_prob + self.gain * (ordinal - softmax_prob)
        mixed = mixed.clamp(min=0)
        return mixed / mixed.sum(dim=1, keepdim=True).clamp(min=1e-8)
