import torch
import math
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat

def distill_loss(output, target, invalid_only=False):
    """拉向冻结教师的视差。教师预测在 output['teacher_disp']。"""
    pred = output["disp_pred"]
    teacher = output.get("teacher_disp")
    if teacher is None:
        return pred.sum() * 0.0
    if teacher.dim() == 4:
        teacher = teacher.squeeze(1)
    if pred.dim() == 4:
        pred = pred.squeeze(1)
    teacher = teacher.to(device=pred.device, dtype=pred.dtype)
    if teacher.shape[-2:] != pred.shape[-2:]:
        teacher = F.interpolate(
            teacher.unsqueeze(1), size=pred.shape[-2:], mode="bilinear", align_corners=True
        ).squeeze(1)
    diff = (pred - teacher.detach()).abs()
    valid = (target["valid"] >= 0.5).to(device=pred.device)
    if valid.shape[-2:] != pred.shape[-2:]:
        valid = F.interpolate(valid.float().unsqueeze(1), size=pred.shape[-2:], mode="nearest").squeeze(1) > 0.5
    mask = ~valid if invalid_only else torch.ones_like(valid)
    mask = mask & torch.isfinite(diff) & torch.isfinite(teacher)
    if mask.sum() == 0:
        return pred.sum() * 0.0
    return diff[mask].mean()


def mixlap_loss(output, target, loss_gamma=0.9, max_disp=192):
    disp_gt = target['disp']
    valid = target['valid']
    valid = ((valid >= 0.5) & (disp_gt < max_disp))
    if valid.sum() == 0:
        return torch.sum(output['delta_disp_preds'][0]) * 0.0
    
    lap_loss = 0.0
    n_predictions = len(output['delta_disp_preds'])
    for i in range(n_predictions):
        i_weight = loss_gamma**(n_predictions - i - 1)
        disp_pred = output['delta_disp_preds'][i].squeeze(1)
        weights = output['delta_info_preds'][i][:, :2]
        # laplace likelihood loss
        log_b = torch.clamp(output['delta_info_preds'][i][:, 2], min=0, max=10)
        term0 = (disp_gt - disp_pred).abs() * torch.exp(-log_b) + log_b + math.log(2)
        term1 = (disp_gt - disp_pred).abs() + math.log(2)
        lap_term = torch.logsumexp(weights[:, :2], dim=1) - torch.logsumexp(weights[:, :2] - torch.stack([term0, term1], dim=1), dim=1)
        lap_loss += i_weight * lap_term[valid.bool() & ~torch.isnan(lap_term)].mean()

    return lap_loss

def init_loss(output, target, max_disp=192):
    prob = output['init']
    disp_gt = target['disp']
    valid = target['valid']
    n_bins = prob.shape[1]
    # Keep tensors on the same device/dtype for scatter_reduce_ under mixed precision.
    disp_gt = disp_gt.to(prob.device)
    valid = valid.to(prob.device)
    valid = ((valid >= 0.5) & (disp_gt < max_disp))
    if valid.sum() == 0:
        return torch.tensor(0.0, device=disp_gt.device)
    disp_gt = torch.clamp(disp_gt, min=0, max=max_disp-1)
    idx_bins = torch.linspace(0, max_disp, n_bins, device=disp_gt.device, dtype=disp_gt.dtype).view(1, n_bins, 1, 1)
    label = F.softmax(-(idx_bins - disp_gt.unsqueeze(1)).abs(), dim=1)
    # softmax before kl
    prob = F.softmax(prob, dim=1)
    kl_loss = -(torch.log(torch.clamp(prob, min=1e-6)) * label).sum(dim=1)
    return kl_loss[valid.bool() & ~torch.isnan(kl_loss)].mean()

def gradient_loss(output, target, scales=2):
    """多尺度梯度匹配损失（NBS 的 L_gm）：惩罚预测误差的空间梯度，
    鼓励误差在平滑区平滑、在边缘处锐利（而非弥散的小噪声）。"""
    disp_pred = output['disp_pred']
    disp_gt = target['disp'].to(disp_pred.device)
    valid = (target['valid'] >= 0.5).to(disp_pred.device)

    loss = 0.0
    diff = disp_pred - disp_gt
    v = valid
    for k in range(scales):
        grad_x = diff[:, :, 1:] - diff[:, :, :-1]   # (B, H, W-1)
        grad_y = diff[:, 1:, :] - diff[:, :-1, :]   # (B, H-1, W)
        vx = v[:, :, 1:] & v[:, :, :-1]
        vy = v[:, 1:, :] & v[:, :-1, :]
        if vx.sum() > 0:
            loss = loss + grad_x.abs()[vx].mean()
        if vy.sum() > 0:
            loss = loss + grad_y.abs()[vy].mean()
        if k < scales - 1:
            diff = F.interpolate(diff.unsqueeze(0), scale_factor=0.5, mode='bilinear', align_corners=True).squeeze(0)
            v = F.interpolate(v.float().unsqueeze(0), scale_factor=0.5, mode='nearest').squeeze(0).bool()
    return loss / scales


class WAFTCriterion(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.weight_dict = {}
        if 'mixlap' in self.cfg.WAFT.LOSS[0]:
            self.weight_dict.update({'mixlap': 1.0})
            self.weight_dict.update({'init': 1.0})
        elif 'wprob' in self.cfg.WAFT.LOSS[0]:
            self.weight_dict.update({'mixlap': 1.0})
            self.weight_dict.update({'kl': 1.0})
        # 升级3：梯度匹配损失权重（0 = 关闭）
        self.grad_weight = float(getattr(cfg.WAFT, 'GRADIENT_LOSS_WEIGHT', 0.5))
        if self.grad_weight > 0:
            self.weight_dict.update({'grad': self.grad_weight})
        # 升级1：DPI 辅助监督（仅 use_dpi 时 loss_dict 里有 'dpi'）
        self.weight_dict.update({'dpi': 1.0})
        distill_cfg = getattr(cfg.WAFT, "DISTILL", None)
        self.distill_weight = float(getattr(distill_cfg, "WEIGHT", 0.0) or 0.0) if distill_cfg is not None else 0.0
        self.distill_invalid_only = bool(getattr(distill_cfg, "INVALID_ONLY", False)) if distill_cfg is not None else False
        if distill_cfg is not None and bool(getattr(distill_cfg, "ENABLED", False)) and self.distill_weight > 0:
            self.weight_dict.update({"distill": self.distill_weight})
        
    def forward(self, outputs, targets, log):
        loss_dict = {}
        epe = (outputs['disp_pred'] - targets['disp']).abs()
        valid = (targets['valid'] >= 0.5).to(epe.device)
        metrics = {
            'EPE': epe[valid].mean(),
            'BP-1': (epe[valid] > 1).float().mean().item(),
            'BP-2': (epe[valid] > 2).float().mean().item(),
            'D1': ((epe[valid] > 3) & (epe[valid] / targets['disp'][valid] > 0.05)).float().mean().item()
        }
        
        if 'mixlap' in self.cfg.WAFT.LOSS[0]:
            loss = init_loss(outputs, targets, max_disp=self.cfg.WAFT.MAX_DISP)
            loss_dict.update({'init': loss})
            metrics.update({'init': loss.item()}) 
            loss = mixlap_loss(outputs, targets, loss_gamma=0.9, max_disp=self.cfg.WAFT.MAX_DISP)
            loss_dict.update({'mixlap': loss})
            metrics.update({'mixlap': loss.item()})
            # 升级3：梯度匹配损失
            if self.grad_weight > 0:
                loss = gradient_loss(outputs, targets)
                loss_dict.update({'grad': loss})
                metrics.update({'grad': loss.item()})
            # 升级1：DPI 辅助监督（仅 use_dpi 时 outputs 有 'dpi_disp'）
            if 'dpi_disp' in outputs:
                dpi_epe = (outputs['dpi_disp'] - targets['disp']).abs()
                loss = dpi_epe[valid].mean()
                loss_dict.update({'dpi': loss})
                metrics.update({'dpi': loss.item()})
            if "distill" in self.weight_dict:
                loss = distill_loss(
                    outputs,
                    targets,
                    invalid_only=self.distill_invalid_only,
                )
                loss_dict.update({"distill": loss})
                metrics.update({"distill": loss.item()})
        elif 'wprob' in self.cfg.WAFT.LOSS[0]:
            n_bins = (int)(self.cfg.WAFT.LOSS[0].split('_')[-1]) + 1
            tasks = self.cfg.WAFT.ITERATIVE_MODULE.TASK
            lap_loss, kl_loss = wprob_loss(outputs, targets, n_bins, loss_gamma=0.9, max_disp=self.cfg.WAFT.MAX_DISP)
            loss_dict.update({'mixlap': lap_loss})
            loss_dict.update({'kl': kl_loss})
            metrics.update({'mixlap': lap_loss})
            metrics.update({'kl': kl_loss})
        else:
            raise ValueError(f"Unknown WAFT loss type: {self.cfg.WAFT.LOSS[0]}")
        
        return loss_dict, metrics
        
def build_criterion(cfg):
    if cfg.ALGORITHM == "waft":
        return WAFTCriterion(cfg)
    else:
        raise ValueError(f"Unknown algorithm: {cfg.ALGORITHM}")
    
