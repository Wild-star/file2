import math

import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from timm.layers import Mlp
from einops import rearrange

from model.iterative import fetch_iterative_module
from model.encoder import fetch_feature_encoder
from model.utils import Padder, disp_warp, gaussian_weights
from model.fusion import MatchingBranch, SparseCorrAnchor, GEVCostAnchor, GlobalMatcher, GatedFusion, GWCEFusion, LRCWarpFusion
from model.init_epipolar_cost import InitEpipolarCost
from model.adabins_widths import AdaptiveBinWidths
from model.bin_attractors import InverseAttractors
from model.log_binomial import ConditionalLogBinomial
from model.ordinal_bins import OrdinalBinMix
from model.gma import GlobalMotionAggregation
from model.scale_field import ScaleField
from model.stitch import AffinityMask, DetailStem, SnapSelect

def freeze_module(module):
    for p in module.parameters():
        p.requires_grad = False
    for p in module.buffers():
        p.requires_grad = False

class WAFT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.task = cfg.WAFT.ITERATIVE_MODULE.TASK
        self.iters = len(self.task)
        self.n_bins = (int)(cfg.WAFT.LOSS[0].split('_')[-1]) + 1
        # 升级1（DPI）：提前读 fusion 配置，判断 encoder 是否返回单目深度
        _fusion_cfg = cfg.WAFT.FUSION if 'FUSION' in cfg.WAFT else None
        self.use_dpi = bool(_fusion_cfg is not None and _fusion_cfg.ENABLED and getattr(_fusion_cfg, 'USE_DPI', False))
        self.use_scale_field = bool(getattr(cfg.WAFT, "SCALE_FIELD", False))
        self.encoder, self.enc_dim, self.factor = fetch_feature_encoder(
            cfg.WAFT.FEATURE_ENCODER, return_depth=self.use_dpi or self.use_scale_field
        )
        if self.use_scale_field and getattr(self.encoder, "depth_head", None) is not None:
            for p in self.encoder.depth_head.parameters():
                p.requires_grad = False
        self.hidden_dim = self.enc_dim
        self.prop_decoder = fetch_iterative_module(cfg.WAFT.ITERATIVE_MODULE.PROP_ITER, input_dim=self.hidden_dim)
        self.prop_proj = Mlp(self.enc_dim*2, self.hidden_dim, self.hidden_dim, use_conv=True)
        self.delta_decoder = fetch_iterative_module(cfg.WAFT.ITERATIVE_MODULE.DELTA_ITER, input_dim=self.hidden_dim)
        self.delta_proj = Mlp(self.enc_dim*2+self.hidden_dim+1, self.hidden_dim, self.hidden_dim, use_conv=True)
        
        self.max_disp = cfg.WAFT.MAX_DISP
        self.bin_spacing = str(getattr(cfg.WAFT, "BIN_SPACING", "linear")).lower()
        self.adabins = None
        if self.bin_spacing == "adaptive":
            self.adabins = AdaptiveBinWidths(self.hidden_dim, self.n_bins)
        self.attractors = None
        if bool(getattr(cfg.WAFT, "BIN_ATTRACTORS", False)):
            self.attractors = InverseAttractors(self.hidden_dim)
        self.log_binomial = None
        if bool(getattr(cfg.WAFT, "LOG_BINOMIAL", False)):
            self.log_binomial = ConditionalLogBinomial(self.hidden_dim, self.n_bins)
        self.ordinal_bins = None
        if bool(getattr(cfg.WAFT, "ORDINAL_BINS", False)):
            self.ordinal_bins = OrdinalBinMix(self.hidden_dim, self.n_bins)
        self.scale_field = None
        if self.use_scale_field:
            self.scale_field = ScaleField(
                self.hidden_dim,
                bound=float(getattr(cfg.WAFT, "SCALE_FIELD_BOUND", 1.0)),
                pool=int(getattr(cfg.WAFT, "SCALE_FIELD_POOL", 8)),
                scale_lim=float(getattr(cfg.WAFT, "SCALE_FIELD_SCALE_LIM", 0.5)),
                shift_lim=float(getattr(cfg.WAFT, "SCALE_FIELD_SHIFT_LIM", 16.0)),
                r_max=float(getattr(cfg.WAFT, "SCALE_FIELD_R_MAX", 400.0)),
            )
        self.gma = None
        if bool(getattr(cfg.WAFT, "GMA", False)):
            self.gma = GlobalMotionAggregation(
                self.hidden_dim,
                heads=int(getattr(cfg.WAFT, "GMA_HEADS", 4)),
                pool=int(getattr(cfg.WAFT, "GMA_POOL", 4)),
            )
        self.delta_mask_head = Mlp(self.hidden_dim, self.hidden_dim, 4*9, use_conv=True)
        self.delta_dist_head = Mlp(self.hidden_dim, self.hidden_dim, 4, use_conv=True)
        self.delta_disp_head = Mlp(self.hidden_dim, self.hidden_dim, 1, use_conv=True)
        self.prop_mask_head = Mlp(self.hidden_dim, self.hidden_dim, 4*9, use_conv=True)
        self.prop_bins_head = Mlp(self.hidden_dim, self.hidden_dim, self.n_bins, use_conv=True)
        self.use_stitch = bool(getattr(getattr(cfg.WAFT, "STITCH", None), "ENABLED", False))
        if self.use_stitch:
            self.detail_stem = DetailStem()
            self.affinity_mask = AffinityMask(net_ch=self.hidden_dim)
            self.snap = SnapSelect()

        # ------------------------------------------------------------------ #
        # FusionWarp 融合模块（可消融，默认关闭 → 等价原版）
        # ------------------------------------------------------------------ #
        fusion_cfg = cfg.WAFT.FUSION if 'FUSION' in cfg.WAFT else None
        self.fusion_enabled = bool(fusion_cfg is not None and fusion_cfg.ENABLED)
        self.use_global_init = self.fusion_enabled and bool(fusion_cfg.USE_GLOBAL_INIT)
        self.use_gated_fusion = self.fusion_enabled and bool(getattr(fusion_cfg, 'USE_GATED_FUSION', False))
        # GatedFusion 需要「局部相关锚」作为输入之一，故 use_gated_fusion 隐含 use_anchor
        self.use_anchor = self.fusion_enabled and (bool(fusion_cfg.USE_ANCHOR) or self.use_gated_fusion)
        self.anchor_kind = getattr(fusion_cfg, 'ANCHOR_KIND', 'corr') if fusion_cfg is not None else 'corr'

        # GWCE 补充式旁路（v3）：学习 WAVE GWCE + PCW，取代旧替换式三件套
        # （开 GWCE 时强制关闭 use_anchor/use_global_init/use_gated_fusion，避免重复注入）
        self.use_gwce = self.fusion_enabled and bool(getattr(fusion_cfg, 'GWCE_ENABLED', False))
        self.use_lrc = self.fusion_enabled and bool(getattr(fusion_cfg, 'LRC_ENABLED', False))
        self.use_init_cost = self.fusion_enabled and bool(getattr(fusion_cfg, 'INIT_COST_ENABLED', False))
        if self.use_gwce or self.use_lrc or self.use_init_cost:
            self.use_global_init = False
            self.use_gated_fusion = False
            self.use_anchor = False
        if self.use_lrc or self.use_init_cost:
            self.use_gwce = False
        if self.use_init_cost:
            self.use_lrc = False

        if self.use_anchor:
            mch = fusion_cfg.MATCH_CH
            self.matching_branch = MatchingBranch(ch=mch, out_ch=mch)
            if self.anchor_kind == 'corr':
                self.corr_anchor = SparseCorrAnchor(
                    C=mch, G=fusion_cfg.CORR_GROUPS, R=fusion_cfg.CORR_RADIUS, out_ch=self.hidden_dim,
                    multi_scale=bool(getattr(fusion_cfg, 'CORR_MULTI_SCALE', False)))
            elif self.anchor_kind == 'gev':
                self.gev_anchor = GEVCostAnchor(
                    C=mch, G=4, K=fusion_cfg.GEV_K, R=fusion_cfg.GEV_R, Cv=8,
                    out_ch=self.hidden_dim, agg_kind=fusion_cfg.GEV_AGG_KIND)
            else:
                raise ValueError(f"Unknown FUSION.ANCHOR_KIND: {self.anchor_kind}")

        # GlobalMatcher 同时服务两个用途：d_gm 作为初始视差起点（USE_GLOBAL_INIT），
        # g_feat 作为全局上下文供 GatedFusion 门控融合（USE_GATED_FUSION）
        if self.use_global_init or self.use_gated_fusion:
            n_disp = fusion_cfg.GM_NDISP if fusion_cfg.GM_NDISP is not None else (self.max_disp // 8)
            self.global_matcher = GlobalMatcher(C=self.enc_dim, heads=fusion_cfg.GM_HEADS, n_disp=n_disp)

        if self.use_gated_fusion:
            self.gated_fusion = GatedFusion(C=self.hidden_dim)

        # GWCE 补充式旁路构建（v3）：MatchingBranch + 三路并行编码 + 零初始化 Fusion
        if self.use_lrc:
            self.lrc = LRCWarpFusion(
                C_enc=self.enc_dim, hidden=self.hidden_dim,
                fuse_ch=int(getattr(fusion_cfg, 'FUSION_CH', 32)))

        if self.use_init_cost:
            mch = fusion_cfg.MATCH_CH
            self.matching_branch = MatchingBranch(ch=mch, out_ch=mch)
            self.init_cost = InitEpipolarCost(
                n_bins=self.n_bins,
                d_samples=int(getattr(fusion_cfg, 'INIT_COST_SAMPLES', 64)),
                groups=int(getattr(fusion_cfg, 'INIT_COST_GROUPS', 8)),
            )

        if self.use_gwce:
            mch = fusion_cfg.MATCH_CH
            self.matching_branch = MatchingBranch(ch=mch, out_ch=mch)
            self.gwce = GWCEFusion(
                C_match=mch, C_enc=self.enc_dim, hidden=self.hidden_dim,
                G=fusion_cfg.CORR_GROUPS, R=fusion_cfg.CORR_RADIUS,
                disp_kernel=fusion_cfg.DISP_PRIOR_KERNEL, fuse_ch=fusion_cfg.FUSION_CH,
                use_corr=bool(getattr(fusion_cfg, 'GWCE_CORR', True)),
                use_warp=bool(getattr(fusion_cfg, 'GWCE_WARP', True)),
                use_disp_prior=bool(getattr(fusion_cfg, 'GWCE_DISP_PRIOR', True)))

        # 升级1（DPI）：深度 → 视差 warm start 头（零初始化 → 初始等价原版）
        if self.use_dpi:
            self.dpi_head = nn.Sequential(
                nn.Conv2d(1, self.hidden_dim, 3, padding=1), nn.SiLU(inplace=True),
                nn.Conv2d(self.hidden_dim, 1, 1),
            )
            nn.init.zeros_(self.dpi_head[-1].weight)
            nn.init.zeros_(self.dpi_head[-1].bias)

        if self.fusion_enabled and bool(getattr(fusion_cfg, 'TRAIN_ONLY_INIT_COST', False)) and self.use_init_cost:
            for p in self.parameters():
                p.requires_grad = False
            for p in self.matching_branch.parameters():
                p.requires_grad = True
            for p in self.init_cost.parameters():
                p.requires_grad = True

    def train(self, mode=True):
        super().train(mode)
        depth_head = getattr(self.encoder, "depth_head", None)
        if self.use_scale_field and depth_head is not None:
            depth_head.eval()
        return self

    def normalize_image(self, img):
        '''
        @img: (B,C,H,W) in range 0-255, RGB order
        '''
        tf = torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], inplace=False)
        return tf(img/255.0).contiguous()

    def convex_upsample(self, info, mask):
        N, C, H, W = info.shape
        mask = mask.view(N, 1, 9, 2, 2, H, W)
        mask = torch.softmax(mask, dim=2)
        up_info = F.unfold(info, [3, 3], padding=1)
        up_info = up_info.view(N, C, 9, 1, 1, H, W)
        up_info = torch.sum(mask * up_info, dim=2)
        up_info = up_info.permute(0, 1, 4, 2, 5, 3)
        return up_info.reshape(N, C, 2*H, 2*W)

    def _bin_centers(self, max_disp, device, dtype):
        n = self.n_bins
        if self.bin_spacing == "log":
            t = torch.linspace(0, 1, n, device=device, dtype=dtype)
            k = 4.0
            return max_disp * (torch.exp(k * t) - 1) / (math.exp(k) - 1)
        return torch.linspace(0, max_disp, n, device=device, dtype=dtype)

    def forward(self, sample, disp_init=None):
        """ Estimate disparity between pair of frames """
        output = {}
        image1 = self.normalize_image(sample['img1'])
        image2 = self.normalize_image(sample['img2'])
        padder = Padder(image1.shape, factor=self.factor)
        image1 = padder.pad(image1)
        image2 = padder.pad(image2)

        fmap1, fmap2, net, depth = self.encoder(torch.stack([image1, image2], dim=1))
        s1 = s2 = None
        if self.use_stitch:
            s1, s2 = self.detail_stem(image1)
        n, _, h, w = fmap1.shape

        # ---- 匹配分支（方向3）：从原始图像提匹配友好特征（1/4 分辨率）----
        m1 = m2 = None
        if self.use_anchor or self.use_init_cost or (self.use_gwce and self.gwce.use_corr):
            m1 = self.matching_branch(image1)
            m2 = self.matching_branch(image2)

        idx_bins_2x = self._bin_centers(self.max_disp / 2, fmap1.device, fmap1.dtype).view(1, self.n_bins, 1, 1)
        idx_bins_1x = self._bin_centers(self.max_disp / 1, fmap1.device, fmap1.dtype).view(1, self.n_bins, 1, 1)

        prop_hidden = self.prop_proj(torch.cat([fmap1, fmap2], dim=1))
        prop_hidden = self.prop_decoder(prop_hidden)
        if self.adabins is not None:
            centers01 = self.adabins.centers_norm(prop_hidden)
            if self.attractors is not None:
                centers01 = self.attractors.refine(centers01, prop_hidden)
            idx_bins_2x = centers01 * (self.max_disp / 2)
            idx_bins_1x = centers01 * self.max_disp
        prob_mask = .25 * self.prop_mask_head(prop_hidden)
        prob_bins = self.prop_bins_head(prop_hidden)
        if self.use_init_cost:
            m1s, m2s = F.avg_pool2d(m1, 2, 2), F.avg_pool2d(m2, 2, 2)
            cost_logits = self.init_cost(m1s, m2s)
            if cost_logits.shape[-2:] != prob_bins.shape[-2:]:
                cost_logits = F.interpolate(
                    cost_logits, size=prob_bins.shape[-2:], mode="bilinear", align_corners=True
                )
            prob_bins = prob_bins + cost_logits
        prob_up = self.convex_upsample(prob_bins, prob_mask)
        output['init'] = padder.unpad(prob_up)
        prob_bins = F.softmax(prob_bins, dim=1)
        if self.log_binomial is not None:
            prob_bins = self.log_binomial.mix(prop_hidden, prob_bins)
        if self.ordinal_bins is not None:
            prob_bins = self.ordinal_bins.mix(prop_hidden, prob_bins)
        disp_bins = torch.sum(prob_bins * idx_bins_2x, dim=1, keepdim=True)

        # ---- GlobalMatcher（方向2 + 融合上下文）：全范围相关 + 交叉注意力 ----
        # d_gm 直接回归初始视差（USE_GLOBAL_INIT=True 时替换 bins 分类起点）
        # g_feat 全局上下文特征（USE_GATED_FUSION=True 时供 GatedFusion 门控融合）
        rel_depth = None
        if self.scale_field is not None and depth is not None:
            rel_depth = depth.detach()
        disp = disp_bins
        g_feat = None
        if self.use_global_init or self.use_gated_fusion:
            d_gm, g_feat = self.global_matcher(fmap1, fmap2)  # (B,1,H/2,W/2), (B,C,H/2,W/2)
            if self.use_global_init:
                disp = d_gm

        # ---- 升级1（DPI）：单目深度 warm start（零初始化 → 初始等价原版）----
        if self.use_dpi and depth is not None:
            depth_up = F.interpolate(depth.unsqueeze(1), size=disp.shape[-2:],
                                     mode='bilinear', align_corners=True)  # 1/4 → 1/2
            disp_dpi = self.dpi_head(depth_up)   # (B,1,H/2,W/2)，深度 → 视差增量
            disp = disp + disp_dpi
            # 辅助监督输出（迭代里 detach 会切断初始视差梯度，故单独输出供损失监督）
            disp_dpi_full = F.interpolate(disp_dpi * 2, scale_factor=2,
                                          mode='bilinear', align_corners=True)
            output['dpi_disp'] = padder.unpad(disp_dpi_full).squeeze(1)

        if disp_init is not None:
            disp = padder.pad(disp_init.unsqueeze(1))
            disp = F.interpolate(disp, scale_factor=0.5, mode='bilinear', align_corners=True) * 0.5

        delta_disp_preds = []
        delta_info_preds = []
        for itr in range(self.iters):
            disp = disp.detach()
            warped_fmap2 = disp_warp(fmap2, disp, padding_mode='zeros')
            net = self.delta_proj(torch.cat([fmap1, warped_fmap2, net, disp], dim=1))

            # ---- 锚 + 门控融合（方向1 + 深度融合）：局部相关锚，可选 GatedFusion 融合全局上下文 ----
            if self.use_anchor:
                # disp 从 1/2 降到 1/4（与匹配特征同尺度），视差 ×0.5
                disp_q = F.interpolate(disp, scale_factor=0.5, mode='bilinear', align_corners=True) * 0.5
                if self.anchor_kind == 'corr':
                    anchor = self.corr_anchor(m1, m2, disp_q)
                else:  # gev
                    _, anchor = self.gev_anchor(m1, m2, disp_q)
                # 上采样回 1/2，与 delta_proj 输出同尺度
                anchor = F.interpolate(anchor, size=fmap1.shape[-2:], mode='bilinear', align_corners=True)
                if self.use_gated_fusion:
                    # 门控融合：空间自适应地融合「局部相关锚」与「全局上下文 g_feat」
                    fused = self.gated_fusion(anchor, g_feat)
                    net = net + fused
                else:
                    net = net + anchor

            if self.gma is not None:
                net = self.gma(fmap1, net)
            net = self.delta_decoder(net)
            # GWCE 补充式旁路（v3）：三路编码融合残差注入（Fusion 零初始化 → 初始等价原版）
            if self.use_gwce:
                net = net + self.gwce(m1, m2, fmap1, warped_fmap2, disp)
            if self.use_lrc:
                net = net + self.lrc(fmap1, warped_fmap2, disp)
            info = self.delta_dist_head(net)
            delta_disp = self.delta_disp_head(net)
            mask = .25 * self.delta_mask_head(net)
            if self.use_stitch:
                mask = mask + self.affinity_mask(net, s1, s2)
            disp = disp + delta_disp
            if self.scale_field is not None and rel_depth is not None:
                disp = disp + self.scale_field(net, rel_depth, disp)
            disp_up = self.convex_upsample(disp * 2, mask)
            info_up = self.convex_upsample(info, mask)
            if self.use_stitch and itr == self.iters - 1:
                disp_up, edge, gain = self.snap(disp_up, s1, image1, image2, info_up)
                if self.training:
                    output['snap_edge'] = edge
                    output['snap_gain'] = gain.detach().mean()
            delta_disp_preds.append(disp_up)
            delta_info_preds.append(info_up)

        output['delta_disp_preds'] = [padder.unpad(disp) for disp in delta_disp_preds]
        output['delta_info_preds'] = [padder.unpad(info) for info in delta_info_preds]
        if self.iters > 0:
            disp_final = output['delta_disp_preds'][-1].squeeze(1)
            output['disp_pred'] = disp_final
        else:
            disp_final = torch.sum(F.softmax(output['init'], dim=1) * idx_bins_1x, dim=1)
            output['disp_pred'] = disp_final
        
        return output

    def inference(self, sample, size=None, factor=1.0, disp_init=None): 
        sample = {
            'img1': F.interpolate(sample['img1'], scale_factor=factor, mode='bilinear', align_corners=True),
            'img2': F.interpolate(sample['img2'], scale_factor=factor, mode='bilinear', align_corners=True)
        }
        disp_init = None if disp_init is None else F.interpolate(disp_init.unsqueeze(1), scale_factor=factor, mode='bilinear', align_corners=True).squeeze(1) * factor

        if size is None:
            output = self.forward(sample, disp_init=disp_init)
            for k in output.keys():
                if 'disp' in k:
                    ratio = 1/factor
                else:
                    ratio = 1
                if isinstance(output[k], list):
                    for i in range(len(output[k])):
                        output[k][i] = F.interpolate(output[k][i], scale_factor=1/factor, mode='bilinear', align_corners=True) * ratio
                else:
                    if output[k].dim() == 4:
                        output[k] = F.interpolate(output[k], scale_factor=1/factor, mode='bilinear', align_corners=True)
                    else:
                        output[k] = F.interpolate(output[k][:, None], scale_factor=1/factor, mode='bilinear', align_corners=True).squeeze(1) * ratio
            return output
        
        img1 = sample['img1']
        img2 = sample['img2']
        padder = Padder(img1.shape, size=size)
        img1 = padder.pad(img1)
        img2 = padder.pad(img2)
        disp_init = None if disp_init is None else padder.pad(disp_init)
        hstep = size[0] - 16
        wstep = size[1] - 16
        gau = gaussian_weights(size[0], size[1], device=img1.device).view(1, size[0], size[1])
        b, _, h, w = img1.shape
        weights = torch.zeros((b, h, w), device=img1.device, dtype=img1.dtype)
        output = {}
        for idx_h in range(0, h, hstep):
            for idx_w in range(0, w, wstep):
                rh = min(idx_h + size[0], h)
                rw = min(idx_w + size[1], w)
                lh = rh - size[0]
                lw = rw - size[1]
                sample_patch = {}
                sample_patch['img1'] = img1[:, :, lh:rh, lw:rw]
                sample_patch['img2'] = img2[:, :, lh:rh, lw:rw]
                disp_init_patch = None if disp_init is None else disp_init[:, lh:rh, lw:rw]
                output_patch = self.forward(sample_patch, disp_init=disp_init_patch)
                for k in output_patch.keys():
                    if k not in output:
                        if isinstance(output_patch[k], list):
                            output[k] = []
                            for t in output_patch[k]:
                                if t.dim() == 4:
                                    output[k].append(torch.zeros((b, t.shape[1], h, w), device=t.device, dtype=t.dtype))
                                else:
                                    output[k].append(torch.zeros((b, h, w), device=t.device, dtype=t.dtype))
                        else:
                            t = output_patch[k]
                            if t.dim() == 4:
                                output[k] = torch.zeros((b, t.shape[1], h, w), device=t.device, dtype=t.dtype)
                            else:
                                output[k] = torch.zeros((b, h, w), device=t.device, dtype=t.dtype)
                    if isinstance(output_patch[k], list):
                        for i in range(len(output_patch[k])):
                            output[k][i][..., lh:rh, lw:rw] += output_patch[k][i] * gau
                    else:
                        output[k][..., lh:rh, lw:rw] += output_patch[k] * gau
                weights[:, lh:rh, lw:rw] += gau
        
        for k in output.keys():
            if 'disp' in k:
                ratio = 1/factor
            else:
                ratio = 1
            if isinstance(output[k], list):
                for i in range(len(output[k])):
                    output[k][i] = padder.unpad(output[k][i] / weights)
                    output[k][i] = F.interpolate(output[k][i], scale_factor=1/factor, mode='bilinear', align_corners=True) * ratio
            else:
                output[k] = padder.unpad(output[k] / weights)
                if output[k].dim() == 4:
                    output[k] = F.interpolate(output[k], scale_factor=1/factor, mode='bilinear', align_corners=True)
                else:
                    output[k] = F.interpolate(output[k][:, None], scale_factor=1/factor, mode='bilinear', align_corners=True).squeeze(1) * ratio
        
        return output
    
    def heirarchical_inference(self, sample, size=None, factor_list=None):
        output = {}
        disp_init = None
        for i in range(len(factor_list)):
            output = self.inference(sample, size=size, factor=factor_list[i], disp_init=disp_init)
            disp_init = output['disp_pred']

        return output
