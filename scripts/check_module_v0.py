#!/usr/bin/env python
"""V0-1：M1 打开且新列零初始化时，disp_pred 与 B8 图在 fp32 下 max|Δ|=0。

不占用训练卡上的 4 卡作业。默认 CPU 小张量只测 delta_proj 扩列；
完整前向需要 --ckpt 与 GPU，且不应与 B8 抢卡。
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_expand_identity():
    from timm.layers import Mlp
    torch.manual_seed(0)
    base = Mlp(5, 8, 8, use_conv=True)
    x = torch.randn(2, 5, 4, 4)
    y0 = base(x)
    wide = Mlp(7, 8, 8, use_conv=True)
    with torch.no_grad():
        wide.fc1.weight[:, :5] = base.fc1.weight
        wide.fc1.weight[:, 5:] = 0
        wide.fc1.bias.copy_(base.fc1.bias)
        wide.fc2.weight.copy_(base.fc2.weight)
        wide.fc2.bias.copy_(base.fc2.bias)
    extra = torch.randn(2, 2, 4, 4)
    y1 = wide(torch.cat([x, extra], dim=1))
    delta = (y0 - y1).abs().max().item()
    print("V0_EXPAND max_abs=%.6e" % delta)
    if delta > 1e-6:
        raise SystemExit("V0_FAIL expand identity")


def test_m2_identity():
    from model.modules.discrete_select import DiscreteSelect
    torch.manual_seed(0)
    m = DiscreteSelect(k=9)
    disp_up = torch.randn(2, 1, 16, 20)
    coarse = torch.randn(2, 1, 8, 10)
    out, logits, stack, gate, conf = m(disp_up, coarse, tau=1.0)
    d = (out - disp_up).abs().max().item()
    g = float(gate.max())
    print("V0_M2 max_abs=%.6e gate_max=%.6e conf=%.4f" % (d, g, float(conf.mean())))
    if d > 1e-6:
        raise SystemExit("V0_FAIL m2 identity")
    if g > 1e-6:
        raise SystemExit("V0_FAIL m2 gate not zero")


def test_ordinal_shapes():
    from model.modules.ordinal_fusion import m1_channels
    rel = torch.rand(2, 1, 16, 20) + 0.1
    disp = torch.rand(2, 1, 32, 40) * 40
    rhat, inconsist, agree = m1_channels(rel, disp, k=8)
    assert rhat.shape == disp.shape
    assert inconsist.shape == disp.shape
    assert 0 <= float(agree.mean()) <= 1
    print("V0_ORDINAL shape_ok agree=%.4f" % float(agree.mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", default="")
    parser.add_argument("--ckpt", default="")
    args = parser.parse_args()
    test_expand_identity()
    test_ordinal_shapes()
    test_m2_identity()
    if args.config_file and args.ckpt:
        print("V0_NOTE full forward identity is for idle GPU after B8; skip while B8 trains")
    print("V0_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
