"""AdaBins (Bhat et al., CVPR 2021) bin-width module.

Predicts a per-image partition of [0, max_disp]. Zero-init of the last
linear layer makes softmax uniform, so centers start as equal-width bins.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveBinWidths(nn.Module):
    def __init__(self, in_dim, n_bins, embed_dim=128, nhead=4, nlayers=2, spatial=8):
        super().__init__()
        self.n_bins = n_bins
        self.pool = nn.AdaptiveAvgPool2d((spatial, spatial))
        self.proj = nn.Conv2d(in_dim, embed_dim, kernel_size=1)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.head = nn.Linear(embed_dim, n_bins)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def centers_norm(self, feat):
        """Return bin centers in [0, 1], shape (B, n_bins, 1, 1)."""
        x = self.proj(self.pool(feat))
        b, c, h, w = x.shape
        tok = x.flatten(2).transpose(1, 2)
        tok = self.encoder(tok)
        logits = self.head(tok.mean(dim=1))
        widths = F.softmax(logits, dim=-1)
        # AdaBins: pad min=0, cumsum widths → n_bins+1 edges, midpoints → n_bins centers
        edges = torch.cumsum(
            F.pad(widths, (1, 0), value=0.0),
            dim=-1,
        )
        centers = 0.5 * (edges[:, :-1] + edges[:, 1:])
        return centers.view(b, self.n_bins, 1, 1)
