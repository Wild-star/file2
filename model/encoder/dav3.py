import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from peft import LoraConfig, get_peft_model

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "thirdparty", "Depth-Anything-3", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from depth_anything_3.model.dinov2.dinov2 import DinoV2
from model.layers.dpt import ProjFeats, UpsampleFeats


class DAv3Encoder(nn.Module):
    """Depth Anything 3 Small 骨干。左右图分开编码，特征网格仍对齐到 1/16。"""

    def __init__(self, model_name="vits", alpha=None, r=None, ckpt=None):
        super().__init__()
        if model_name != "vits":
            raise ValueError("当前只接 DA3-SMALL，对应 vits")
        self.dim = 384
        self.idx = [5, 7, 9, 11]
        self.out_c = [int(self.dim * (2 ** (i - 3))) for i in range(4)]
        self.output_dim = self.out_c[0]
        backbone = DinoV2(
            name="vits",
            out_layers=self.idx,
            alt_start=4,
            qknorm_start=4,
            rope_start=4,
            cat_token=True,
        )
        self._load_backbone(backbone, ckpt)
        if r is not None:
            backbone.pretrained = get_peft_model(
                backbone.pretrained,
                LoraConfig(r=r, lora_alpha=alpha, target_modules=["qkv", "proj"]),
            )
        self.backbone = backbone
        self.fmap_proj = ProjFeats(self.dim, self.out_c, lvl=-3)
        self.fmap_upsample = UpsampleFeats(self.output_dim, self.out_c)
        self.hidden_proj = ProjFeats(self.dim * 2, self.out_c, lvl=-3)
        self.hidden_upsample = UpsampleFeats(self.output_dim, self.out_c)

    def _load_backbone(self, backbone, ckpt):
        path = ckpt or "ckpts/da3/model.safetensors"
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
            if "model" in state:
                state = state["model"]
        wanted = backbone.pretrained.state_dict()
        mapped = {}
        for key, value in state.items():
            short = key
            for prefix in ("model.backbone.pretrained.", "backbone.pretrained.", "net.pretrained.", "pretrained."):
                if short.startswith(prefix):
                    short = short[len(prefix):]
                    break
            else:
                continue
            if short in wanted and wanted[short].shape == value.shape:
                mapped[short] = value
        missing = [k for k in wanted if k not in mapped]
        if missing:
            raise RuntimeError("DA3 权重缺 %d 个键，例如 %s" % (len(missing), missing[:5]))
        backbone.pretrained.load_state_dict(mapped, strict=True)

    def forward(self, imgs):
        b, n, _, height, width = imgs.shape
        grid_h, grid_w = height // 16, width // 16
        flat = imgs.reshape(b * n, 3, height, width)
        flat = F.interpolate(flat, (grid_h * 14, grid_w * 14), mode="bilinear", align_corners=True)
        tokens, _ = self.backbone(flat.unsqueeze(1))
        feats = []
        for layer, _camera in tokens:
            patch = layer[:, 0, :, self.dim:]
            feats.append(rearrange(patch, "bn (h w) c -> bn c h w", h=grid_h, w=grid_w))
        fmap_feats = self.fmap_upsample(self.fmap_proj(feats))
        fmaps = rearrange(fmap_feats[0], "(b n) c h w -> b n c h w", n=n)
        hidden_feats = [rearrange(x, "(b n) c h w -> b (n c) h w", n=n) for x in feats]
        hidden = self.hidden_upsample(self.hidden_proj(hidden_feats))[0]
        return fmaps[:, 0], fmaps[:, 1], hidden, None
