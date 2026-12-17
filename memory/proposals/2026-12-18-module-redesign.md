---
title: M1 失败后的模块级改设计（立刻训 M2）
type: spec
updated: 2026-12-18
status: active
author: remote
read_with: memory/MASTER-PLAN.md
---

# M1 失败后的模块级改设计

权威仍是 `MASTER-PLAN.md` 的不变项与门禁。M1 已 `m1_fail_v2`（KITTI D1 改善 0.061 < MDE 0.155）。本文件只改**下一个单变量模块**，对照仍是 **B8**，不重训 M1，不开 M3，不提榜。

## 0. M1 告诉我们什么

| 观察 | 含义 |
| --- | --- |
| 在 `delta_proj` 加 2 通道序关系，10k 最好、40k 回吐 | 又一次「10k 过线、终值吐回」，与 R1/R2 同型 |
| Things 同号变好、ETH3D BP-1 变差 | 合成/真实不同号，即便过 MDE 也过不了 V4 |
| 效应 < 1×MDE | 输入表示微扰进不了噪声底；符合总纲「不要再加零初始化残差小模块」 |
| 额外打开 DAv2 depth head | 参数 +2.7M，归因不干净 |

**结论**：下一刀必须改**决策空间**，不能再往迭代器里塞通道。

## 1. 跨领域抓手（只迁机制，不迁骨干）

| 来源 | WHY | HOW 迁到 WAFT | 明确不迁 |
| --- | --- | --- | --- |
| 我方 U0–U2 / v4 | 边缘带 94.5% 是 9 候选里选错；61.4% 真值已在 1px 内 | 对凸上采样 3×3 做分类，不是回归残差 | — |
| EG-Stereo `2610.33704` | 几何边界（视差拉普拉斯）才是误差源，光度边会误导 | `p_edge` 用 \(\lvert\nabla^2 d\rvert\)，不用 RGB 边 | 不学 GeoEdgeNet 残差修正（E3Stereo 已证零样本负） |
| NMRF DPN `CVPR 2024` | 像素级 top-K 候选，再 WTA | K=9 来自已有 unfold，不再另建代价体 | 不换 NMRF 图推理 |
| IGEV++ `2409.00638` | 多范围体解决粗细粒度 | 留给 M3；本次不动箱 | 不改 `_bin_centers` |
| PromptStereo `2603.01650` | 迭代阶段才是零样本瓶颈 | 改 `disp_up` 之后，不改 DAv2 特征 | 不换 PRU/解码器 |
| BridgeDepth / LACA | DPN 把 40 假设收到 K=2 | 我们 K=10（9+保持），只在边界开门 | 不加重代价体 / Mamba |
| Rethinking mono embed `2607.09284` | 硬把单目钉死会走捷径 | M1 已失败，不再硬对齐单目 | 不重开 M1 |
| ICLR 2026 离散选择 / 序数奖励（RCPO、ordered logit、OPRM） | 多选项 softmax + CE，不是标量残差 | \(\mathcal{L}_{sel}=\mathrm{CE}(z,k^\*)\)，\(k^\*=\arg\min_k\lvert c_k-d_{gt}\rvert\) | 不引入 LLM、不 DPO 整网 |

WAVE / LAS2 / Fast-FS 作**背景行**（协议不同，不混比）。换 DA3 / MoGe / 扩散细化仍禁止。

## 2. 落地模块：M2 几何边界离散选择

插入：`algorithms/waft.py` 每次 `convex_upsample` 得到 `disp_up` 之后。

1. 候选：粗分辨率 `disp×2` 的 3×3 unfold（与凸上采样同一组），再加「保持当前混合」→ **10 类**。
2. 1×1 头（零初始化）出 logits。均匀 softmax ⇒ \(c=1/10\) ⇒ \(g=0\)。
3. 门控 \(g=p_{\mathrm{edge}}\max(0,c-1/10)\)，\(p_{\mathrm{edge}}=\sigma(2(\lvert\nabla^2 \hat d\rvert-\tau))\)，\(\tau=1.0\)（EG-Stereo 几何边定义）。
4. 输出 \(\hat d + g\cdot(c_{k^\mathrm{hard}}-\hat d)\)。第 0 步与 B8 逐位等价。
5. 损失：原 `mixlap_40` + `0.5 * CE`，CE **只在合成稠密 GT 的几何边界带**。真实域无 \(k^\*\)，只评估。
6. 日志：`m2_gate` / `m2_conf` / `m2_acc` / `m2_n_edge`（V0-3 / V1）。

对照：B8 40k。配方：八集、40k、lr 1e-4、batch 16、480×640、`MAX_DISP=320`、`GRADIENT_LOSS_WEIGHT=0`。从 B8 `step_040000.pth` 热启动，新头不在 checkpoint 里（`strict=False`）。

## 3. 门禁（1 万步判生死）

| 档 | 阈值 | 不过 |
| --- | --- | --- |
| V0-1 | 零初始化时 `max\|Δ disp\|=0` | 修实现 |
| V0-2 | 1 万步内非有限 = 0 | 停 |
| V0-3 | 训练末 `m2_gate>0.1` 且改变像素 >1% | 未启用，回设计 |
| V1 | 边界带候选 1px 命中率相对 B8 **+5 点** | 停，不跑满 |
| V2 | KITTI-15 All D1 或 bad@2 ≥ **2×MDE=0.309**，ETH3D BP-1 不劣化超 MDE | 结案负结果，不开 M3 |
| 杀 | Things EPE **>1.20**（必须读 `things` 的 epe，不再误读 KITTI） | 停 |

禁止：重训 M1、开两个 MODULE、SceneFlow-only、KITTI 标签微调提榜、连续边界残差。

## 4. 运行

`bash scripts/run_module_pipeline.sh m2 264843`  
配置：`configs/SynLarge/DAv2S-4-m2.yaml`  
继任占卡：`270460`（等 `264843` 结束）。
