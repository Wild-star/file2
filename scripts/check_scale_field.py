"""Identity and overflow checks for ScaleField. Exit 0 only if both pass."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from model.scale_field import ScaleField

g = ScaleField(48, bound=1.0, pool=8, scale_lim=0.5, shift_lim=16.0, r_max=400.0).cuda()
net = torch.randn(2, 48, 32, 40, device="cuda")
depth = torch.rand(2, 48, 60, device="cuda")
disp = torch.rand(2, 1, 32, 40, device="cuda") * 40
out = g(net, depth, disp)
delta = out.abs().max().item()
print(f"scale_field_identity_max_delta={delta:.3e}")
if delta > 1e-5:
    raise SystemExit("scale field identity check failed")

with torch.no_grad():
    g.low.weight.normal_(0, 5)
    g.low.bias.normal_(0, 5)
    g.high.weight.normal_(0, 5)
    g.high.bias.normal_(0, 5)
    net = torch.randn(2, 48, 32, 40, device="cuda") * 50
    depth = torch.rand(2, 48, 60, device="cuda") * 1e4
    disp = torch.rand(2, 1, 32, 40, device="cuda") * 300
    out = g(net, depth, disp)
print(f"scale_field_stress_max={out.abs().max().item():.4f} finite={bool(torch.isfinite(out).all())}")
if not torch.isfinite(out).all():
    raise SystemExit("scale field stress check produced non-finite values")
print("scale_field_checks_ok")
