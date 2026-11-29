---
title: 文献核验清单与决策映射（立体匹配主线）
type: research
updated: 2026-11-27
status: active
audience: agent
method: arXiv API + abs 页面逐条核验编号与摘要
---

> **勘误（2026-11-27，读源码核对后）** 本文中以下两类表述不成立，以 `proposals/2026-11-27-model-design-v1.md` 第 0 节为准：
> 1. "WAFT 每轮重算 `net`、不留跨迭代隐藏态"错误——`waft.py:294` 的 `delta_proj` 把上一轮 `net` 作为输入，隐藏态是携带的。真正可比于 Selective-Stereo 的点是：低频（ViT@1/16）与高频（`res_convs`@1/2）在 `final_mlp` 里**固定拼接**，没有自适应选择权重。
> 2. "`disp.detach()` 使误差传播弱 / 应去掉 detach"不成立——RAFT（`raft.py:123`）、RAFT-Stereo（`raft_stereo.py:109`）、IGEV（`igev_stereo.py:200`）均 detach，是惯例。迭代加深只应由 P0-d 实测曲线决定。
> 受影响位置：A8 / 3.1 表 / 3.5 节 / E2-3 / P3-b / "迭代中的隐藏态"一条。


# 文献核验清单与决策映射

方法说明：本文件的每条 arXiv 编号都通过 `export.arxiv.org/api/query` 或 `arxiv.org/abs/*` 页面**逐一核验过标题**，不再依赖记忆。写作过程中出现过两次记忆错误（把 IGEV 记成 2303.15241、把 Selective-Stereo 记成 2404.08344，实际分别是流体物理与控制论论文），因此凡未在本文表格中出现的编号一律视为未核实。

---

## 一、核验通过的论文

| # | 标题 | arXiv / 出处 | 核验方式 | 核心机制（来自摘要原文） |
|---|---|---|---|---|
| 1 | FoundationStereo: Zero-Shot Stereo Matching | 2501.09898，CVPR 2025 | abs 页 | 1M 合成对 + 自动自筛选；**side-tuning 骨干把视觉基础模型的单目先验适配进立体**；长程上下文推理用于代价体滤波 |
| 2 | Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching | 2512.11130v2（更新 2026-03） | arXiv API | 蒸馏压成单骨干 + blockwise NAS 搜代价滤波 + 迭代模块结构化剪枝；**自动伪标签管线整理 1.4M in-the-wild 立体对**；比 FoundationStereo 快 >10× |
| 3 | Robust Synthetic-to-Real Transfer for Stereo Matching（DKT） | 2403.07705，CVPR 2024 | abs 页 | GT 微调**破坏**域泛化，伪标签微调可保住；用冻结教师 + EMA 教师 + 学生三网络，按 GT 与伪标签差异动态调权 |
| 4 | Iterative Geometry Encoding Volume for Stereo Matching（IGEV） | 2303.06615，CVPR 2023 | arXiv API | 组合几何编码体（几何+上下文+局部匹配细节），迭代索引更新视差；**用 GEV 先回归一个准确的迭代起点**以加速收敛 |
| 5 | Selective-Stereo: Adaptive Frequency Information Selection | 2403.00486，CVPR 2024 | arXiv API | 固定感受野导致"边缘高频与平滑区低频不能兼顾"，于是丢失细节/边缘模糊/无纹理区误匹配；SRU 自适应融合多频隐藏视差，CSA 生成融合权重 |
| 6 | Depth Anything V2 | 2406.09414 | arXiv API | **用合成图替代全部带标注真实图**，放大教师、再用大规模伪标签真实图桥接教学；25M–1.3B 多尺度 |
| 7 | MoGe-2: Accurate Monocular Geometry with Metric Scale and Sharp Details | 2507.02546 | abs 页标题 | 度量尺度 + 锐利细节的单目几何 |
| 8 | VGGT: Visual Geometry Grounded Transformer | 2503.11651，CVPR 2025 | abs 页 | 一次前向直接回归相机参数、点图、深度、点轨迹；**一秒内重建**；可直接当特征骨干 |
| 9 | Speedy MASt3R | 2503.10017 | arXiv API | MASt3R 单对推理在 A40 上 198.16 ms，瓶颈在 ViT 编解码与 FastNN；用 FlashMatch/GraphFusion/FP16 加速 |
| 10 | Deep S2P: Integrating Learning Based Stereo Matching Into the Satellite Stereo Pipeline | 2603.21882 | arXiv API | 把 **StereoAnywhere、MonSter、FoundationStereo** 及卫星微调版 MonSter 集成进卫星管线；指出常用指标（MAE）**已饱和**，结构保真度才区分得开 |

补充（从 #10 的正文引用可确认其存在，但本文件未单独核验编号的）：StereoAnywhere、MonSter —— 二者与 FoundationStereo 并列为 2026 年可部署的通用立体模型。

---

## 二、这十篇给出的五条判断

### 1. "合成数据有害"这个结论站不住，真正的机制是"用 GT 微调"

- DKT（#3）的摘要原话：在真实场景微调后"domain generalization ability can be seriously degraded"；**GT 微调退化，伪标签微调保住泛化**。
- DA-V2（#6）的配方更彻底：它**把全部带标注真实图都换成了合成图**，然后用大规模**伪标签真实图**做桥接。这条路走到了 ViT-L/1.3B 的通用单目模型。
- 两条独立证据指向同一件事：**合成数据不是污染源，带 GT 的窄域继续训练才是**；真实域数据应该以**伪标签/无监督**形式进入，而不是以 GT 形式进入。

对我们的直接含义：v12 退化有三个候选原因（数据窄化、GT 监督过拟合、训练步数过长），DKT 与 DA-V2 支持后两者，2.3 节的配方对比支持第一个。**这三个可以用一次对照（12 集配方、无 GT、4 万步）分辨。**

### 2. SOTA 与我们的差距不在骨干，在数据规模、代价滤波、迭代深度

- FoundationStereo（#1）同样是"冻结单目基础模型 + 轻量适配"，与我们的 DAv2 + LoRA 同构；差别是三处：1M 自筛选合成对、长程上下文代价体滤波、22–32 次迭代。
- Fast-FoundationStereo（#2）进一步说明"精度可以蒸馏进小骨干"，同时**用 1.4M in-the-wild 伪标签对**补充训练——这恰好是我们在本地能做、却没做的那一步（`datasets/ETH3D` 27 景 + `datasets/WMGStereo` 31 场景都在手上，且 WMGStereo 自带视差 GT 与有效掩码，可当伪标签源或半监督源）。

### 3. 我们缺的两个具体机制，文献里已有现成答案

- **初始视差不是分类出来的，是回归出来的**：IGEV（#4）用几何编码体回归迭代起点。我们的 `waft.py:231-259` 是 41 箱分类 + softmax 期望，`decisions.md` 里"分类步 1D 代价体"被结案，但**"回归起点"这个方向没被试过**（`USE_GLOBAL_INIT` 开关在 `waft.py:95` 存在但从未启用）。
- **迭代中的隐藏态不该只用当前帧**：Selective-Stereo（#5）指出固定感受野导致"边缘高频丢失 + 无纹理区误匹配"——这正是我们 bad@3 长尾的表现；它的解法是多频隐藏视差自适应融合，而不是加一个新损失。我们的迭代只把 `net` 逐帧重算（`waft.py:294`），没有任何跨迭代隐藏态保留。

### 4. 单目/几何基础模型：能借的是先验，不是替代

- DA-V2 已是我们骨干（#6）。
- MoGe-2（#7）提供度量尺度，但摘要层面未见逐像素置信度；我们真正缺的是置信度，不是尺度。换它属于换骨干，成本高、收益不明。
- VGGT（#8）能力强、<1s、可当骨干，但与专用立体器的精度差一个量级（立体要亚像素，它给的是点图）；MASt3R 单对 198 ms（#9），做校验器都偏慢。
- 结论：这一层**不进入主线**，可留作"离线交叉校验工具"（用 VGGT/MASt3R 的几何一致性给最坏样本打标签，帮助人工定位长尾）。

### 5. 评估口径本身是个研究问题

Deep S2P（#10）明确指出常用指标已经饱和，结构保真度才区分得开不同方法。这支持我们诊断文档里 E0-3/E0-4 的优先级：**先把"0.02 个百分点的差异是否有意义"这个问题解决**，再谈新模块。否则我们是在用饱和指标做分不出胜负的比较。

---

## 三、按文献强度排序的行动清单

| 优先级 | 动作 | 文献依据 | 改动量 | 需要 GPU |
|---|---|---|---|---|
| 1 | 官方 12 集配方 4 万步对照（验证"窄化"假设） | #1 的数据观 + 本地配方对比 | 改 yaml | 是（约 10 h） |
| 2 | 用官方权重当冻结教师，加蒸馏/伪标签正则（DKT） | #3 直接对应 | `loss.py` 加一项 | 是 |
| 3 | 真实无标签数据（ETH3D/WMGStereo）以伪标签形式混入 | #3 + #6 + #2 | dataloader + 训练集 | 是 |
| 4 | 推理时迭代 3→6/9/12 的曲线 | #4/#5 的迭代范式 | 不改代码（手工改 TASK） | 否 |
| 5 | 初始视差回归替代 41 箱分类（启用 `USE_GLOBAL_INIT` 或改 IGEV 式回归） | #4 | 中等 | 是 |
| 6 | 跨迭代隐藏态融合（Selective-Stereo 的 SRU 思路） | #5 | 中等 | 是 |
| 7 | 换骨干到 MoGe-2/DA-V2-L | #7 | 大（权重不兼容） | 是 |

**建议只做 1–4**，5/6 需要先有 E0-3 的误差棒，7 不做。

---

## 四、与我们既有结论的冲突点

1. `decisions.md` 写"代价体、左右互查、分类步小表，充分训练后没有真实域收益" —— 但 #1 的 SOTA 恰恰靠代价体滤波（长程上下文），#4 靠几何编码体。**冲突不在"代价体有没有用"，而在"在 3 次迭代 + 41 箱分类的框架里有没有用"。** 建议把结案理由限定为"在当前迭代深度与初始化方式下"，而不是全局。
2. `memory/plan.md` 的候选顺序是"光照不变白化 → 遮挡双路径 → 生成式细化"。按文献强度，这两条都不是首要：#1/#2 指向数据与迭代，#3 指向监督形式。建议把顺序改为"监督形式（伪标签/蒸馏）→ 数据组成 → 迭代深度 → 遮挡 → 白化 → 生成式"。
3. `decisions.md` 的"不要在 KITTI 训练标签上微调"是对的，且与 #3 一致（GT 微调破坏泛化）。但推论不能是"所以只能做合成"：#3/#6 给出的第三条路是**伪标签真实数据**，这条没有被试过。

---

## 五、未核实

1. MonSter、StereoAnywhere 的具体编号、机制、数字（只知道它们存在且被 #10 集成）。
2. Depth Anything 3 是否存在、能力如何（arXiv 标题检索未直接命中，可能命名不同）。
3. 各篇的具体指标数字（KITTI D1/bad@3、ETH3D BP-1 等）——本文件只引用摘要级声明与机制，未进正文表格核数字。要数字需逐篇读 HTML 表格。
4. Fast-FoundationStereo 的"3.25"、Selective-IGEV 的"3.2"等二手数字未核。
5. TPAMI 2025 扩展版（DOI 10.1109/TPAMI.2025.3584847）只核了 DOI 与标题，未读全文。
