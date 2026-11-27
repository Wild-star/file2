---
title: 第二轮核验结果（编号、数字口径、误记更正）
type: research
updated: 2026-11-27
status: active
audience: agent
method: arXiv API id_list 验证 + 论文 HTML 表格原文检索
---

# 第二轮核验结果

本文件只回答一件事：上一版报告里标 `[待核]` 的项，现在核成了什么，以及**核出了哪些错误**。

---

## 一、核验结果总表

| 原待核项 | 结果 | 证据 |
|---|---|---|
| MonSter | **存在，正式名 MonSter++，arXiv 2501.08643**（v1 2025-01 为 MonSter，v2 2025-09 改名 MonSter++） | arXiv API id_list 返回标题核对 |
| StereoAnywhere | **存在，arXiv 2412.04472**《Stereo Anywhere: Robust Zero-Shot Deep Stereo Matching Even Where Either Stereo or Mono Fail》 | 同上 |
| MASter | **未找到**。arXiv 全库检索无同名立体匹配论文，只有一位音频方向作者 "Aaron Master" | arXiv search 页 + 标题检索 |
| Marigold | **arXiv 2312.02145**《Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation》 | arXiv API 标题检索 |
| GeoWizard | **arXiv 2403.12013**《GeoWizard: Unleashing the Diffusion Priors for 3D Geometry Estimation from a Single Image》 | 同上 |
| Metric3D v2 | **arXiv 2404.15506**《Metric3Dv2: A Versatile Monocular Geometric Foundation Model for Zero-shot Metric Depth and Surface Normal Estimation》 | arXiv API id_list |
| Depth Anything 3 是否存在 | **存在，arXiv 2511.10647**《Depth Anything 3: Recovering the Visual Space from Any Views》 | arXiv API 标题检索 |
| FoundationStereo 的 KITTI-15 D1=2.8 是否成立 | **成立但有条件**，见第二节，原写法需要更正 | 论文 HTML Table 2 原文 |
| Selective-Stereo 的榜首声明 | 弱化：论文自述"KITTI 2012/2015、ETH3D、Middlebury 榜首（截至发表）"；正文写明 KITTI 2015 上 Selective-IGEV **用 16 次迭代**在各指标第一 | 论文 HTML 正文 |
| 置信度线（Poggi / LAF-Net） | **仍未核到**：组合查询只命中 2008.06447，未命中 Poggi 综述与 LAF-Net 的 arXiv 条目 | 两次查询合计 20 条结果无匹配 |

**本轮纠正的编号记忆错误（4 个）**：

| 我原先记的 | 实际是什么 | 正确编号 |
|---|---|---|
| Marigold = 2404.12392 | 凝聚态物理《Melting and polymorphic transitions in liquid》 | 2312.02145 |
| FlowFormer = 2203.15107 | 机器人《Motion Planning for Agile Legged Locomotion》 | 2203.16194 |
| StereoAnywhere = 2411.13632 | 人像生成《ID-Patch》 | 2412.04472 |
| GeoWizard 无 | — | 2403.12013 |

累计 8 次编号记忆错误。结论：**任何未走 API 验证的编号都不可信，包括我自己写的。**

---

## 二、最重要的更正：FoundationStereo 的 KITTI 数字口径

论文 HTML Table 2（零样本泛化对比）原文，列为 Middlebury BP-2 / ETH3D BP-1 / KITTI-12 D1 / KITTI-15 D1：

| 方法 | Middlebury | ETH3D | KITTI-12 | KITTI-15 |
|---|---|---|---|---|
| CREStereo++ | 14.8 | 4.4 | 4.7 | 5.2 |
| DSMNet | 13.8 | 6.2 | 6.2 | 6.5 |
| HVT-RAFT | 10.4 | 3.0 | 3.7 | 5.2 |
| RAFT-Stereo | 12.6 | 3.3 | 4.7 | 5.5 |
| Selective-IGEV | 9.2 | 5.7 | 4.5 | 5.6 |
| IGEV | 8.8 | 4.0 | 5.2 | 5.7 |
| IGEV++ | 7.8 | 4.1 | 5.1 | 5.9 |
| NMRF | 7.5 | 3.8 | 4.2 | 5.1 |
| **Ours (Scene Flow)** | 5.5 | 1.8 | **3.2** | **4.9** |
| Selective-IGEV* | 7.5 | 3.4 | 3.2 | 4.5 |
| **Ours** | 1.1 | 0.5 | **2.3** | **2.8** |

表格说明原文：第一块"只用 Scene Flow 训练"；第二块"允许在任何现有数据集上训练，但排除四个目标域"。

**更正内容**：我上一版写"FoundationStereo KITTI-15 D1 2.8"，如果读者拿它与我们的 3.34 对比，是**错误对比**——2.8 是"多数据集训练 + 排除目标域"条件下的数字，同论文"只用 Scene Flow"条件下是 **4.9**。而 IGEV 的零样本 KITTI-15 是 5.7、IGEV++ 是 5.9（这两行来自同一张表，比单独论文自报更可比）。

对我们的含义有三点：
1. 我们的官方权重（12 集、40 万步）KITTI-15 D1 = 3.20，**已经好于表中所有"仅 Scene Flow"的方法**，接近"允许任意非目标域数据"这一档的 2.8。
2. 因此"换更强的架构"并不是显然的出路——先用同口径确认我们的 3.20 ~ 3.34 处于哪一档，再谈差距。
3. 引用 SOTA 数字时必须带条件（训练数据范围），否则会误导决策。这一点应写进 `memory/decisions.md` 的指标口径一节。

---

## 三、新核到的三篇 2025 关键工作（机制层面）

### MonSter++（2501.08643）

摘要原文要点：立体匹配与多视图立体"都从对应搜索里恢复度量深度，因而面对同一个困境——匹配线索有限的病态区域"。做法是**双分支**：把单目深度与多视图深度融合，
- **置信度引导**自适应选择可靠的多视图线索，用来纠正单目深度的**尺度歧义**；
- 反过来，精化后的单目预测在病态区域引导多视图估计；
- 这种**迭代互增强**把"粗的物体级单目先验"变成"细的像素级几何"；
- 实时版 RT-MonSter++ 用级联搜索 + 多尺度深度融合。

**对 WAFT 的判定**：这是 v14 想做的事的完整版。v14 是"冻结单目形状 → median 对齐 → 有界尺度/平移 → 残差"，即**单向往立体里注入**；MonSter++ 是**双向 + 置信度引导**。若 v14 结果无效，下一刀不是换参数化，而是改成"置信度引导的双向修正"。

### Stereo Anywhere（2412.04472）

摘要原文要点：把几何约束与**单目深度视觉基础模型**的鲁棒先验耦合，**双分支架构**，并引入新的**代价体融合机制**处理无纹理区域、遮挡、非朗伯表面。

**判定**：与 MonSter++、FoundationStereo 构成同一个方法论共识——**单目先验必须与立体构成双分支/融合结构，而不是在主网络输出后加一个残差头**。三篇独立 2025 工作都这么做，这是对 v14 结构选择最强的外部反证。

### Depth Anything 3（2511.10647，2025-11）

摘要原文要点：从任意数量视图预测空间一致几何（可无相机位姿）；两个关键结论是"**一个普通的 transformer（如 vanilla DINO 编码器）作为骨干就够，不需要架构特化**"与"单一 depth-ray 预测目标可免去多任务学习"；教师-学生训练使其细节与泛化达到 DA2 水平；新视觉几何 benchmark 上全面 SOTA，**相机位姿精度比 VGGT 高 44.3%、几何精度高 25.1%**，单目深度也优于 DA2；全部用公开学术数据集训练。

**判定**：若将来要换骨干，DA3 比 MoGe-2 更对口——同属 DINO 家族（我们骨干就是 DINOv2 系），且它证明"不需要架构特化"。

### 另外两篇（生成式线，仅核身份）

- Marigold（2312.02145）：从 Stable Diffusion 派生、保持其先验的仿射不变单目深度；**单卡两天、只用合成数据即可微调**；在多个数据集 SOTA，个别场景增益 >20%。
- GeoWizard（2403.12013）：扩展 Stable Diffusion **联合预测深度与法线**，并设计按场景分布拆分的策略提升保真度；主张生成式模型比判别式更能处理病态问题。

两者都属"生成式替代判别式"路线，成本（推理）与我们批量评估需求冲突，仍列 P3。

---

## 四、仍未核实（本轮尝试过但失败）

1. **Poggi 的置信度综述与 LAF-Net**：两次查询共 20 条结果未命中。置信度线目前只有 `2008.06447`（Self-adapting confidence estimation for stereo）一篇可用。
2. **Selective-Stereo 的具体 D1 数值**：HTML 中 Table 6 只有 caption，表格内容未落到文本层（可能是图片）。只确认了"Selective-IGEV 用 16 次迭代在 KITTI 2015 所有指标第一"与"Selective-RAFT 的 D1-all 比 RAFT-Stereo 好 10.44%"。
3. **StereoDiffusion / DiffusionStereo**：未检索。
4. **MASter**：疑似不存在，或与 MonSter 混淆。
5. **Fast-FoundationStereo 的"3.25"**：仍未核（未读其正文表格）。
6. 所有"边界 EPE 降 9.5–14.3%"、"MAE 降 30–41%"、"44.3%/25.1%" 均来自各论文**摘要自述**，非第三方复现。

---

## 五、对已有报告的影响

| 报告内容 | 是否需要改 |
|---|---|
| "FoundationStereo KITTI-15 D1 2.8，与我们 3.34 差距明显" | **必须改**：2.8 是多数据集条件；同条件（Scene Flow only）是 4.9；我们的 3.20 已优于表中所有单数据集方法 |
| "v14 是加残差，层级低于 PromptStereo" | **加强**：MonSter++ 与 Stereo Anywhere 也从另一侧支持"必须双分支 + 置信度引导" |
| "光流/立体/稠密预测三领域覆盖" | 补齐 MonSter++/Stereo Anywhere/DA3/Metric3Dv2/Marigold/GeoWizard；仍缺 Poggi 置信度线 |
| "MASter 是 SOTA 之一" | **删除**：不存在或名称有误 |
| 论文总数 | 由 20 增至 **26 篇**（新增 2501.08643、2412.04472、2511.10647、2404.15506、2312.02145、2403.12013） |
