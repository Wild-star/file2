---
title: 立体匹配方向调研与"思维怪圈"结构诊断
type: research
updated: 2026-11-27
status: active
audience: agent
scope: 代码事实核对 + 外部文献 + 方案设计
---

> **勘误（2026-11-27，读源码核对后）** 本文中以下两类表述不成立，以 `proposals/2026-11-27-model-design-v1.md` 第 0 节为准：
> 1. "WAFT 每轮重算 `net`、不留跨迭代隐藏态"错误——`waft.py:294` 的 `delta_proj` 把上一轮 `net` 作为输入，隐藏态是携带的。真正可比于 Selective-Stereo 的点是：低频（ViT@1/16）与高频（`res_convs`@1/2）在 `final_mlp` 里**固定拼接**，没有自适应选择权重。
> 2. "`disp.detach()` 使误差传播弱 / 应去掉 detach"不成立——RAFT（`raft.py:123`）、RAFT-Stereo（`raft_stereo.py:109`）、IGEV（`igev_stereo.py:200`）均 detach，是惯例。迭代加深只应由 P0-d 实测曲线决定。
> 受影响位置：A8 / 3.1 表 / 3.5 节 / E2-3 / P3-b / "迭代中的隐藏态"一条。


# 立体匹配方向调研与怪圈诊断

本文只写能被核对的东西：代码结论给 `文件:行号`，外部结论给论文与出处，无法核实的写 `[待核]`。文末列未覆盖部分。

---

## 一、结论摘要

1. **怪圈不是模型能力问题，是选择压力问题。** 训练脚本的"变好"和"停机"只看合成集 Things 的 EPE（`main.py:104-112`、`main.py:367-380`），而目标是 KITTI 真实域 D1/bad@3。任何在合成集上收敛更深的改动都会被奖励，即使它在真实域是负收益。
2. **微调数据比官方预训练数据更窄、更合成。** 官方权重 `DAv2S-4.pth` 的配方是 12 个数据集 + 40 万步 + LR 5e-4（`configs/SynLarge/DAv2S-4.yaml`）；四轮微调全部只用 6 个数据集 + 4 万步 + LR 1e-4（`configs/SynLarge/DAv2S-4-ctrl-v12.yaml`、`-scale-v14.yaml`）。官方配方里的 `unrealstereo4k`、`carlahighres`、`spring`、`tartanground`、`fallingthings`、`fsd`、`wmgstereo` 在微调时被全部去掉。**所以 v12 观察到的"合成变好、KITTI 变差"不是"合成微调必然伤真实域"，而是"把权重从宽分布拉到窄分布"。**
3. **分辨率不足使过去三条结案结论都缺误差棒。** v12 只跑一次（`memory/decisions.md` 明写"只做一次"），而它要分辨的模块效应是 0.02–0.14 个百分点（3.60 vs 3.62 vs 3.58）。在跨 seed 方差未知时，这三条"没赢"的结论可能有一半是噪声。
4. **代码里已经堆了 9 个可选模块开关，全部默认关闭**（GMA、SCALE_FIELD、BIN_SPACING=adaptive、BIN_ATTRACTORS、LOG_BINOMIAL、ORDINAL_BINS、GWCE、LRC、INIT_COST、GLOBAL_INIT、GATED_FUSION、DPI）。这是"问题表征锁定"的物质证据：四轮改动全部落在"迭代残差 + 1D 分类箱"这同一个自由度上。
5. **迭代只有 3 步，而当前 SOTA 用 12–32 步。** `configs/SynLarge/DAv2S-4.yaml` 的 `TASK: ['delta','delta','delta']`；FoundationStereo 用 22–32 次 GRU 迭代。3 步迭代在困难区域无法收敛，这直接对应急剧抬升的 bad@3 长尾，而"再加一个模块"补不了迭代深度的缺口。
6. **外部有直接解释 v12 现象的论文**：DKT-Stereo（CVPR 2024，arXiv:2403.07705）证明带 GT 的微调会让泛化在训练早期就崩塌，机理是"不一致区域过拟合"，并给出教师/EMA 蒸馏方案；TPAMI 2025 扩展（DOI 10.1109/TPAMI.2025.3584847）把它推广到光流。
7. **骨干方向本身没错**：FoundationStereo（CVPR 2025，arXiv:2501.09898）正是"冻结 DepthAnythingV2 + 轻量适配器"，KITTI-15 D1 2.8。差别不在骨干，而在 **1M 自筛选高保真合成数据 + 代价体滤波 + 32 次迭代**。
8. **单目基础模型给不了我们缺的东西**：MoGe-2 / DepthPro / DA-V2 都不输出可校准的逐像素置信度 `[待核]`，且边缘飞点严重；把骨干从 ViT-S 换到 ViT-L 属第 3 层优先级。
9. **本地可做的真实域评估材料比 memory 记录的更多**：`datasets/ETH3D/two_view_training_gt`（27 景，含 GT）与 `datasets/WMGStereo`（31 场景合成渲染，含视差 GT、有效掩码、天空掩码、实例/材质分割）都在本地；但**本地仓库缺 `bridgedepth/dataloader/datasets.py` 与 `synthetic.py`，训练入口跑不起来**（推理入口可跑，已验证）。
10. **优先级建议**：先做零 GPU 的三件事（噪声底、误差解剖、推理时迭代扩展），再谈新模块；真实数据混合微调与教师蒸馏是最有证据支撑的两条低成本改动。

---

## 二、代码事实地图

### 2.1 前向数据流（`algorithms/waft.py`）

| # | 步骤 | 位置 | 形状/分辨率 |
|---|---|---|---|
| 1 | 图像归一化（ImageNet 均值方差） | `waft.py:188-193` | 原图 0-255 → 归一化 |
| 2 | Padder 对齐到 factor 16 的倍数 | `waft.py:218-220` | H×W |
| 3 | 编码器双图前向，返回 `fmap1,fmap2,net,depth` | `waft.py:222` | fmap 1/4；net 1/4；depth 1/4（仅 `SCALE_FIELD`/DPI 时返回） |
| 4 | 分类箱中心（线性或 log） | `waft.py:205-211,231-232` | 41 箱（`mixlap_40` → n_bins=41，`waft.py:36`） |
| 5 | prop 解码器产出 `prob_bins`（1/2 分辨率） | `waft.py:234-243` | B×41×H/2×W/2 |
| 6 | 凸上采样得到 `init`；softmax 期望得到初始视差 | `waft.py:252-259` | 初始 disp 1/2 分辨率 |
| 7 | 迭代 3 次：warp → delta 解码 → delta_disp → convex upsample | `waft.py:291-330` | 全程 1/2 分辨率，输出 1× |
| 8 | 尺度场可选注入（在 delta_disp 之后、凸上采样之前） | `waft.py:325-326` | 1/2 分辨率 |
| 9 | 输出最后一帧 `disp_pred` | `waft.py:334-339` | 输入分辨率 |

**关键实现约定**：

- 每一轮 `disp = disp.detach()`（`waft.py:292`）。梯度只经单步 delta，不跨迭代回传。这意味着**尺度场每步注入的修正只能收到单步梯度**，与"希望它学到全局尺度校准"的设计意图不匹配。
- `delta_disp_head` 是 1×1 卷积（`waft.py:86`），迭代残差是逐像素线性读出，无局部邻域混合，能力上限受此限制。
- 三个头共享同一个 `net`：`delta_dist_head`（信息量 4 通道）、`delta_disp_head`（视差 1 通道）、`delta_mask_head`（上采样 mask 36 通道）。
- 推理有两种模式：整图（`waft.py:343-365`）与**分块+高斯加权融合**（`waft.py:367-428`），后者是为大图准备的。
- 没有任何**置信度/不确定性输出**。`delta_dist_head` 的 4 通道只在损失里用（`loss.py:22-30`），没有转成可用的置信图。

### 2.2 模块与开关清单

| 开关 | 位置 | 默认 | 作用 | 第 0 步等价 |
|---|---|---|---|---|
| `GMA` | `waft.py:77-83`、`model/gma.py` | False | 外观注意力聚合运动特征，末层 1×1 零初始化 | 是 |
| `SCALE_FIELD` | `waft.py:67-76,325-326`、`model/scale_field.py` | False | 冻结单目深度 median 对齐 + 有界 log 尺度 + 有界平移 + 有界高频残差 | 是（low/high 全零初始化） |
| `BIN_SPACING=adaptive` | `waft.py:54-57`、`model/adabins_widths.py` | linear | 图自适应箱宽 | 否（改变初始视差分布） |
| `BIN_ATTRACTORS` | `waft.py:58-60`、`model/bin_attractors.py` | False | ZoeDepth 反距离吸引子，gain=0 | 是 |
| `LOG_BINOMIAL` | `waft.py:61-63` | False | log-binomial 混合，gain=0 | 是 |
| `ORDINAL_BINS` | `waft.py:64-66` | False | DORN 序数混合，gain=0 | 是 |
| `FUSION.*`（GWCE/LRC/INIT_COST/GLOBAL_INIT/GATED_FUSION/DPI） | `waft.py:93-179`、`model/fusion.py`、`model/init_epipolar_cost.py` | 全 False | 匹配分支与代价注入的六种变体 | 多数是（零初始化/门控） |
| `GRADIENT_LOSS_WEIGHT` | `bridgedepth/config/default.py` | 0.5 | 梯度匹配损失权重 | — |

**读法**：这九类开关全部作用在"初始视差 + 迭代残差"这同一处。四轮实验（v6-v10 尺子、v11 GMA、v13/v14 尺度场）都没有离开这个自由度。

### 2.3 官方权重与微调配方的差异（关键证据）

| 项 | 官方 `DAv2S-4.yaml` | v12/v14 微调 |
|---|---|---|
| 训练集 | 12 个：sceneflow, tartanair, crestereo, fsd, sintelstereo, fallingthings, vkitti2, unrealstereo4k, wmgstereo, carlahighres, spring, tartanground | 6 个：sceneflow, tartanair, crestereo, sintelstereo, vkitti2, instereo2k |
| 步数 | 400,000 | 40,000 |
| LR | 5e-4 | 1e-4 |
| batch | 32 | 16 |
| 迭代数 | 3 | 3 |
| 测试集 | things | things + kitti_2015_training_all |
| 停机判据 | — | Things EPE > 1.20 |

官方配方里的 `unrealstereo4k`（高分辨率虚幻渲染）、`carlahighres`（CARLA 高分辨率）、`spring`（高精度真实感合成）、`wmgstereo`（带材质/分割标注的渲染数据）在微调时全部被剔除。**这是一个可检验的替代解释：v12 的 KITTI 退化来自"训练分布窄化"，不是"合成数据本身有害"。**

### 2.4 指标口径核对

- **EPE**：`eval_disp.py` 内按有效像素求平均。
- **D1**：`eval_disp.py:321` `(epe>3) & (epe/disp_gt>0.05)`，与论文口径一致。
- **多卡加总**：`eval_disp.py:333-349` 用 `comm.gather` 收集各卡 `epe/d1/val` 三个列表后在主进程 `d1.sum()/n_val*100`。**分子分母都来自 gather，四卡放大问题已修**。
- **残留问题**：`eval_disp.py:352` `res[f'bad {k}'] = torch.tensor(v).mean()*100` 是"逐卡比例取平均"，而 D1 是"像素加权"。当各卡像素数不同时两者口径不一致，小数据集（如 ETH3D 单景）上偏差会明显。建议统一改为 `sum/总像素`。
- **停机判据**：`main.py:104-112` 取 `result_dict` 里第一个含 `epe` 的项，而 `TEST.TEST=("things","kitti_2015_training_all")`，所以取的是 **Things（合成）EPE**；`main.py:367-380` 的 `KILL_IF_EPE_ABOVE` 用的就是这个数。

### 2.5 本地仓库状态

| 项 | 状态 |
|---|---|
| 推理 `scripts/infer_local.py` | 可跑（实测官方权重与 v11 权重均 `missing=0 unexpected=0`） |
| 训练 `main.py` | **不可跑**：`bridgedepth/dataloader/` 只有 `base/`、`sampler.py`、`transforms.py`，缺 `datasets.py` 与 `synthetic.py`（对比 `下载/local_infer` 有这两个文件） |
| KITTI 数据 | 本地没有（只有 `local_bundle/samples/kitti000000` 两图，无 GT） |
| ETH3D | `datasets/ETH3D/two_view_training_gt`，27 景，89M，含 `disp0GT.pfm` |
| WMGStereo | `datasets/WMGStereo`，31 场景，2.9G，720×1280，含 `disparity`（float16，57–209 px）、`disparity_masks/valid_*.png`、`sky_mask`、`ObjectSegmentation`、`MaterialSegmentation`、`Materials/*.json`、`camview/*.npz`（内参 K、外参 T、HW） |
| 历史日志 | 无（`memory/experiments.md` 引用的 `ckpts/*/log.txt`、`logs/waft-v14-smoke.out` 均不在本地） |

**推论**：`WMGStereo` 不是普通数据——它是带**视差 GT + 有效掩码 + 天空掩码 + 实例/材质分割**的合成渲染集，且坐标/内参齐全。这正是"遮挡双路径"和"材质/光照不变性"实验缺的那块标注，而 `memory/plan.md` 里写"遮挡标签只有合成数据"时没有提到本地已有这份数据。

---

## 三、怪圈的结构化诊断

### 3.1 选择压力与目标错位（第一成因）

训练全程没有一次决策依据来自真实域。判据链条：`EVAL_PERIOD=10000` 触发 `eval_disp` → `_val_epe` 取 things → `KILL_IF_EPE_ABOVE=1.20` 与日志"变好"全看 things（`main.py:104-112,367-380`）。KITTI 虽在 `TEST` 里（只记录，不参与任何自动决策）。

后果：**优化器被允许在合成集上无限制深入，真实域只会被旁观。** 这与所有观察到的现象一致（Things 1.023 → 0.913，KITTI 0.910 → 0.912，D1 3.20 → 3.34）。

### 3.2 训练分布窄化（第二成因，可检验）

见 2.3。这条可以零成本证伪：拿一份**按官方 12 集配方**跑的 4 万步对照（同 batch/LR/步数），若 KITTI D1 不再退化，则"合成有害"假设被推翻，真正原因是分布窄化。

### 3.3 分辨率不足（第三成因）

- 要检测的效应：0.02–0.14 个百分点。
- 已有的误差棒：**零**（v12 单次 run）。
- 结论强度：`decisions.md` 里"尺子线、GMA 线没赢"这三条结案，目前是"在未知方差下比较小数点后两位"。

这一条不修，后面所有比较（包括 v14）都不可信。

### 3.4 改动维度单一（第四成因）

九类开关全部落在"初始视差 + 迭代残差"（2.2）。四轮实验分别动的是：分箱几何（v6-v10）、运动聚合（v11）、尺度变换（v13/v14）。**没有一轮动过：迭代深度、损失的目标域、训练数据组成、评估协议、推理策略。** 这不是"想法不够多"，是"改动的自变量只有一个"。

### 3.5 迭代深度不足（第五成因）

3 步 vs SOTA 12–32 步。且每步 detach（`waft.py:292`），3 步内的误差传播能力极弱。真实域长尾错误（bad@3 3.46 → 3.60 的抬升）典型出现在低纹理/远距离/遮挡边界，这些恰恰需要更多迭代才能收敛。**这一条可以只用推理时间验证：加载官方权重，把 `TASK` 手工延长到 6/9/12 次迭代跑 KITTI 子集，看 bad@3 是否单调下降。零训练成本。**

### 3.6 缺少置信度这条信息通道

网络内部有信息量输出（`delta_dist_head` 4 通道），但从未转成逐像素置信度，也从未用于：损失加权（模糊/遮挡像素降权）、迭代早停、多假设融合、错误区域定位。而外部证据（见 4.6）显示置信度门控修复是当前迭代式匹配的主要改进方向之一。

---

## 四、外部证据

### 4.1 合成→真实微调的负迁移有直接研究

**DKT-Stereo：Robust Synthetic-to-Real Transfer for Stereo Matching**，CVPR 2024，arXiv:2403.07705（CVF 开放获取）。以 IGEV 为例，带 GT 微调 KITTI 后零样本性能崩坏：

| 监督方式 | KITTI12 | KITTI15 | Middlebury | ETH3D |
|---|---|---|---|---|
| 零样本（不微调） | 7.00 | 5.37 | 7.06 | 3.61 |
| GT 微调 | 1.94 | 1.36 | **12.23** | **23.88** |
| 伪标签微调 | 5.18 | 4.37 | 7.01 | 3.34 |

机理解释：按"GT 与伪标签是否一致"分区，**不一致区域**（模型没学到的新知识）才是退化来源，在这些区域直接学 GT 会过拟合细节并毁掉泛化；教师/EMA 蒸馏（DKT 三网络：冻结教师 + EMA 教师 + 学生 + Filter&Ensemble）能同时保住目标域与泛化（DKT-IGEV：ETH3D 7.53、Middlebury 2.22）。

**对我们的意义**：v12 的退化机制与上表同构（继续训练把权重推离原分布），而修法不必是"再想一个模块"，而是**加一个把官方权重作为参照的正则**。另注：该文还报告域泛化预训练方法（ITSA、非对称增强）**无法**阻止微调后退化。

同组扩展：TPAMI 2025，DOI 10.1109/TPAMI.2025.3584847（含光流与 DKT++）。

### 4.2 当前 SOTA 的配方对照

| 方法 | 出处 | 骨干/数据 | 迭代 | KITTI15 D1 | 备注 |
|---|---|---|---|---|---|
| WAFT 系（我们） | — | DAv2-S + LoRA，12 集 400k | 3 | 3.20（官方） | 无代价体 |
| FoundationStereo | CVPR 2025, arXiv:2501.09898 | **冻结 DAv2** + Side-Tuning Adapter，1M 自筛选合成 | 22–32 | 2.8 | 训练代码未开源；权重开源 |
| Fast-FoundationStereo | 2025, arXiv:2512.11130 `[待核]` | 蒸馏版，实时 | — | 3.25 `[待核]` | — |
| Selective-IGEV | 2024 | 代价体 + 选择性相关 | 12 | 3.2 `[待核]` | — |

**关键读法**：SOTA 与我们的差别不在骨干（都是冻结/微调 DAv2），在三点：**数据规模与筛选**、**代价体/大核滤波**、**迭代次数**。`decisions.md` 已把代价体结案，但那个结论是在"3 次迭代 + 41 箱分类"框架下得到的；若迭代数与初始化方式改变，代价体的边际收益可能改变——**结案理由需要限定条件，而不是全局作废**。

### 4.3 训练策略 > 架构的证据

**SEA-RAFT**（ECCV 2024，arXiv:2405.14793）在 RAFT 原骨架上只改训练配方（MoL 混合拉普拉斯损失、直接回归初始流、刚体流预训练、简化结构），在 Spring 上超过 FlowFormer（1px 3.686 vs 4.482），算力仅 486.9 G vs 1715 G。它明确主张"训练策略能赢过架构膨胀"。

**对我们的意义**：我们的 `mixlap_loss`（`loss.py:7-27`）已经是"两项混合 + 学习到的 log_b"结构，与 MoL 同源，但**缺少**：模糊/遮挡像素的判别性降权（现在只有 `valid & gt<max_disp`）、初始流的直接回归（我们用 41 箱分类）、刚体流式的数据课程。这三项都是"改损失/数据，不改结构"的改动。

### 4.4 单目深度基础模型：可用的只有形状，缺的正是我们要的

| 模型 | 输出 | 度量尺度 | 逐像素置信度 | 备注 |
|---|---|---|---|---|
| DA-V2 | 相对视差/深度（metric 变体需内参） | 需内参 | 无 | 我们已用作骨干 |
| MoGe-2（arXiv:2507.02546） | 度量几何 + 点图 | 有（CLS 头） | 无 | AbsRel/失败率优于 DepthPro `[待核]` |
| DepthPro | 度量深度 + 焦距 | 有 | 无 | 边界锐利、表面噪声大 `[待核]` |
| DA-V3 | — | — | — | 2025 末发布，能力未核实 `[待核]` |

**结论**：换单目先验模型不会解决我们的问题，因为我们的问题不是"单目形状不准"（骨干已是 DA-V2），而是"形状到视差的尺度/平移如何被约束"以及"哪些像素不可信"。**后者需要置信度，而所有主流单目基础模型都不提供。**

### 4.5 通用稠密对应模型：精度不够替代，够做粗先验/掩码

MASt3R / VGGT（CVPR 2025）能给稠密对应 + 置信度/位姿，但在视差估计上远达不到亚像素：有报告称 VGGT 对齐后 EPE 约 17 px、MASt3R 约 11–12 px `[待核]`。合理用法是**粗先验或校验器**（限制搜索范围、生成遮挡/歧义掩码、交叉校验两视图一致性），而不是替代匹配器。对一个已经在做窄带相关的系统，这条线的性价比低于第 4.1/4.3 两条。

### 4.6 置信度与迭代修复

- 置信度条件化的循环更新（confidence-conditioned recurrent update）被 2025–2026 的迭代式匹配工作用作"防止过早收敛到错误局部极小"的手段 `[待核：BLMT-Stereo, CVPR 2026]`。
- 立体 TTA 的成熟做法是"轻量残差修复网络 + 置信度引导融合原始与修复视差"，参数量可小到万级 `[待核：online refinement 系工作]`。
- 对我们最省的一条：**不改网络，先把 `delta_dist_head` 的信息量转成置信度**，用于损失加权与误差解剖——零训练成本，且立刻能给"离谱错误变多"定位。

---

## 五、方案设计

分四层，按"证据强度 / 成本"排序。判据统一以 v12（3.34 / 3.60）为对照，且**先建立误差棒再比较**。

### 第 0 层：零 GPU、当天可做（必须先做）

| 实验 | 做法 | 产出 | 判据 |
|---|---|---|---|
| E0-1 推理时迭代扩展 | 加载官方权重与 v11 权重，`TASK` 手工延长 3→6/9/12 | KITTI 子集 bad@3 vs 迭代数曲线 | 若单调下降 ≥0.1pt，说明"迭代不足"是主因，模块线应改判 |
| E0-2 误差解剖 | 用已有预测 + GT，按视差区间、到边缘距离、纹理强度、遮挡边界分层算 EPE/bad@3 | 分层表 + 10 张最坏样本 | 定位长尾落在哪类像素 |
| E0-3 噪声底 | 同权重换评估切片/随机 crop/图像缩放，重复 5 次估 bad@3 标准差；若可能，用同配置换 seed 的短程 run | 一个数：MDE（最小可检测效应） | 之后所有比较以 MDE 为门槛 |
| E0-4 口径统一 | 把 `eval_disp.py:352` 的 bad@k 改为像素加权 | 一致的口径 | 与 D1 同分母 |

成本：E0-1 需补 ETH3D/KITTI 读取（`dataloader` 缺失），约半天；E0-2/E0-3 纯后处理。

### 第 1 层：低成本、强外部证据支撑

| 实验 | 改动位置 | 依据 | 预算 | 认输条件 |
|---|---|---|---|---|
| E1-1 官方 12 集配方对照 | 复制 `DAv2S-4.yaml` 的 `DATASETS.TRAIN`/`MUL` 到新的 4 万步配置 | 2.3 的窄化假设 | 4×A100，约 10 小时 | KITTI D1 ≥ 3.34 且 bad@3 ≥ 3.60 |
| E1-2 真实无标签数据混入 | TRAIN 里加入 ETH3D/WMGStereo 的**无标签或伪标签**样本（占 10–20%） | DKT 的"不一致区域"结论 | 同上 | 同上 |
| E1-3 教师蒸馏正则 | 在 `loss.py` 增加"官方权重输出的蒸馏项"，权重 0.1–0.5，教师冻结 | DKT-Stereo / TPAMI 2025 | 同上 | 主指标不降则停 |
| E1-4 遮挡/模糊降权 | `loss.py:11` 的 `valid` 增加由双向一致性或信息量算出的模糊掩码 | SEA-RAFT MoL 的判别性降权 | 同上 | 同上 |

四者**不要同时开**。建议顺序 E1-1 → E1-3 → E1-2 → E1-4，每个都以 E0-3 的 MDE 判定。

### 第 2 层：结构性改动（需要新代码）

| 实验 | 思路 | 立即能做的最小验证 |
|---|---|---|
| E2-1 置信度门控修复 | 用 `delta_dist_head` 信息量 → 置信度，门控"二次修复"（第二个小迭代头，只在低置信区激活） | 先离线统计"低置信区是否覆盖 80% 的 bad@3 像素" |
| E2-2 遮挡双路径 | 用 WMGStereo 的 `ObjectSegmentation` + 视差不连续造遮挡标签，训练遮挡掩码头；真实域用双向一致性伪标签迁移 | 先量化"合成遮挡先验在 ETH3D 上的迁移精度" |
| E2-3 迭代深度 + 跨步梯度 | 迭代 3→12，去掉 `waft.py:292` 的 detach（或分段 detach），配 E0-1 结论 | 若 E0-1 无收益则不做 |

### 第 3 层：不建议现在做

换骨干到 ViT-L / DINOv3（成本高、与官方权重不兼容）、重建代价体（已结案，需在迭代数改变后重新评估）、扩散细化（推理成本高、评估吞吐下降）。

---

## 六、对 `memory/decisions.md` 的修订建议

| 现结论 | 问题 | 建议 |
|---|---|---|
| "v12 只做一次，不随新想法重跑" | 使所有后续比较失去误差棒 | 改为"v12 需 2–3 个 seed 的短程复现以给出方差；判据用 MDE" |
| "合成集微调让平均误差不动、离谱错误变多" | 只有 1 个样本，且有"数据窄化"这个竞争解释 | 改为可检验假设：**窄化假设**（E1-1 判定）vs **合成有害假设** |
| "代价体已结案" | 结案条件隐含"3 次迭代 + 41 箱分类" | 补限定条件；迭代数若变化需重开 |
| "尺子 / GMA 线结案" | 差异 0.02–0.04pt，无误差棒 | 结论降级为"未检测到效应（分辨率不足）"，等 E0-3 |
| 主线假设"要补的是远近尺度" | 与 E0-2 尚未做过的误差解剖冲突（长尾可能来自遮挡/无纹理） | 先用 E0-2 决定这一假设的优先级 |

---

## 七、待核与未覆盖

1. `[待核]` Fast-FoundationStereo（arXiv:2512.11130）、DenVisCoM、PromptStereo（CVPR 2026）、BLMT-Stereo（CVPR 2026）的编号与数字来自搜索摘要，未逐篇读原文。
2. `[待核]` MoGe-2/DepthPro/DA-V2 的 AbsRel、失败率、边缘飞点比例来自二手比较文章（部分 arXiv 编号可疑），排序可信、具体数字需回原文核。
3. `[待核]` "VGGT EPE≈17px / MASt3R≈12px" 来自单篇报告，未复现。
4. 未覆盖：`model/fusion.py`、`model/iterative/*`、`model/encoder/*` 的内部实现细节（只读了调用点与配置键）。
5. 未覆盖：`main.py` 的 DDP 训练循环与 sampler 行为、`transforms.py` 的增强策略（影响"数据窄化"的解释力，值得单独看）。
6. 未做：E0-1/E0-2/E0-3 的任何实际运行（本地缺 dataloader 与 KITTI GT）。
7. 未核实：`memory/experiments.md` 引用的历史日志（`ckpts/*/log.txt`）不在本地，其中的曲线与 1 万步数字无法复核。
