"""M2：凸上采样 3×3 候选上的离散选择，只在几何边界开门。

不是输出残差。10 类 = 9 个邻域候选 + 保持当前混合。
头零初始化 ⇒ logits 全 0 ⇒ softmax 均匀 ⇒ c=1/10 ⇒ g=0 ⇒ 与无 M2 逐位等价。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_LAP = torch.tensor(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
).view(1, 1, 3, 3)


class DiscreteSelect(nn.Module):
    def __init__(self, k=9):
        super().__init__()
        self.k = int(k)
        self.n_cls = self.k + 1
        self.head = nn.Conv2d(self.n_cls, self.n_cls, kernel_size=1, bias=True)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def candidate_stack(self, coarse_x2, disp_up):
        """coarse_x2: (N,1,H,W) 与 convex_upsample 的 info 同尺度；disp_up: (N,1,2H,2W)。"""
        n, _, h, w = coarse_x2.shape
        unfolded = F.unfold(coarse_x2, kernel_size=3, padding=1).view(n, self.k, h, w)
        cands = unfolded.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        return torch.cat([cands, disp_up], dim=1)

    def edge_prob(self, disp, tau=1.0):
        ker = _LAP.to(device=disp.device, dtype=torch.float32)
        lap = F.conv2d(disp.float(), ker, padding=1).abs()
        return torch.sigmoid((lap - float(tau)) * 2.0).to(dtype=disp.dtype)

    def forward(self, disp_up, coarse_x2, tau=1.0):
        stack = self.candidate_stack(coarse_x2, disp_up)
        logits = self.head(stack)
        prob = F.softmax(logits.float(), dim=1)
        conf = prob.max(dim=1, keepdim=True).values
        gate = self.edge_prob(disp_up.detach(), tau=tau) * (conf - 1.0 / self.n_cls).clamp_min(0)
        gate = gate.to(dtype=disp_up.dtype)
        idx = prob.argmax(dim=1, keepdim=True)
        hard = torch.gather(stack, 1, idx)
        out = disp_up + gate * (hard - disp_up)
        return out, logits, stack, gate, conf


def m2_select_loss(logits, cands, disp_gt, valid, max_disp, tau=1.0):
    """只在稠密 GT 的几何边界带做 CE。返回 loss, acc, n_edge。"""
    if logits is None or cands is None:
        z = torch.zeros((), device=disp_gt.device)
        return z, 0.0, 0
    gt = disp_gt.to(device=logits.device, dtype=torch.float32)
    if gt.dim() == 3:
        gt = gt.unsqueeze(1)
    val = valid.to(device=logits.device)
    if val.dim() == 3:
        val = val.unsqueeze(1)
    val = (val >= 0.5) & (gt < float(max_disp)) & torch.isfinite(gt)
    ker = _LAP.to(device=gt.device, dtype=torch.float32)
    edge = F.conv2d(gt, ker, padding=1).abs() > float(tau)
    mask = (val & edge).squeeze(1)
    n_edge = int(mask.sum().item())
    if n_edge == 0:
        return logits.sum() * 0.0, 0.0, 0
    dist = (cands.float() - gt).abs()
    k_star = dist.argmin(dim=1)
    loss = F.cross_entropy(logits.float(), k_star, reduction="none")
    loss = loss[mask].mean()
    pred = logits.argmax(dim=1)
    hit = (torch.gather(cands.float(), 1, pred.unsqueeze(1)).squeeze(1) - gt.squeeze(1)).abs() < 1.0
    acc = float(hit[mask].float().mean().item())
    return loss, acc, n_edge
