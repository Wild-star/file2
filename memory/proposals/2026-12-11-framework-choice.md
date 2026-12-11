---
title: 模块创新框架选型（框架决定协议，协议决定指标）
type: decision
updated: 2026-12-11
status: active
author: designer
audience: agent
inputs: 已核验论文数字（IGEV 2303.06615 / Selective-Stereo 2403.00486 / DEFOM 2501.09466 / WAFT 2603.24836 / RAFT-Stereo 2109.07547）、盘上数据集清单
---

# 模块创新框架选型

## 0. 结论（2026-12-11 第二次修正，推翻前一版的 IGEV 方案）

**主框架：WAFT-Stereo（ECCV 2026）—— 也就是团队现有的代码库。**
**备选：PromptStereo（CVPR 2026）。**
**IGEV / Selective-IGEV 撤出 base 位置，只保留为"历史下限行"。**

### 0.1 我上一版的错误

上一版建议"降级到 IGEV（2023）/ Selective-IGEV（2024）换取协议可执行"。这是**用错误的代价换问题**：2027 年拿 2024 年的方法当 base，框架上就站不住，审稿人第一句就会问"为什么不基于 2026 的 SOTA"。

### 0.2 事实核查：团队现有的 base 本身就是最新的

| 证据 | 内容 |
|---|---|
| 仓库 | `princeton-vl/WAFT-Stereo`，标注 **[ECCV 2026]**，182 stars，最后更新 **2026-12-07** |
| 权重 | HuggingFace `MemorySlices/WAFT-Stereo`，含 `SynLarge` 目录，作者建议下游直接用 |
| 本地代码 | 就是该官方仓库：`bridgedepth/`、`submission.py`、`configs/eval/eth3d.yaml`、`view_dataset.py` 全部对得上 |
| 提交通道 | `submission.py` 自带 `create_kitti_submission` 等，按 `--dataset eth3d/kitti/...` 出提交文件 |

**结论：我们不是落后，是《比较对象》选错了。** WAFT-Stereo 是当前公开可用的最新立体匹配代码库之一，而且我们已经跑通了它（40k 步 6.25 h、两个权重、v11–v14 全部历史）。

### 0.3 协议不可复现怎么办：换解法，不换框架

WAFT 的 canonical 协议需要 SynLarge（12 数据集 / 330 万对），我们只有 8 集。**解决方式不是降级框架，而是三档报告结构：**

| 档 | 内容 | 作用 |
|---|---|---|
| **① 内部单变量**（唯一判据来源） | 同一 WAFT-8 集配方：baseline vs +模块 | 归因干净。绝对数字不必等于 WAFT 论文 |
| **② 对外锚点** | 用仓库自带 `submission.py` 提交 **KITTI testing / ETH3D testing / Middlebury** | 拿到同榜可比数字，弥补"绝对数字不同源" |
| **③ 文献对照行** | 2026 方法在各自协议下的公开数字（PromptStereo / MonSter++ / DEFOM / GREATEN / WAVE / LAS2 / Fast-FS） | 只作背景，**明确标注协议不同，不混比** |

### 0.4 顺手修掉 ETH3D 的 1 箱畸变

上一版实测：`MAX_DISP=800` + 41 箱 → 1× 箱间距 20 px，ETH3D（视差 1.2–35.5）只落 1 个箱中心，初始分类近乎无效。

**解法：消融实验用 `MAX_DISP=320`。** 这不是我们发明的——**WAFT 论文自己的消融就是 `Dmax=320`**（原文："The maximum disparity is set to D_max=320"），且其消融评估集正是 ETH3D + Middlebury train split。320 下箱间距 8 px，ETH3D 覆盖约 4–5 个箱中心，畸变基本消除。终版提交时再回 800。

## 1. 为什么"框架决定指标"这个逻辑成立

每个框架的论文自带一套**canonical 协议**：固定训练数据 → 固定训练步数 → 固定评估集与指标 → 固定报告格式。选框架等于选协议，协议定下来，指标与评测标准自动确定。

| 框架 | canonical 训练数据 | 我们能否执行 | 后果 |
|---|---|---|---|
| RAFT-Stereo | SceneFlow | ✓ | 可执行，但太弱（5.3M），2026 已不作竞赛性 host |
| **IGEV / Selective-IGEV** | SceneFlow | ✓ | 可执行，但**是 2023/2024 的方法，不能再当 base**（仅留作历史下限行） |
| DEFOM（2025） | SceneFlow 200k | ✓ | 可执行，ViT 系；作备选之一 |
| FoundationStereo | FSD 100 万对 | ✗ | 不可执行 |
| MonSter++ | FTS 约 200 万对 | ✗ | 不可执行 |
| **WAFT-Stereo（ECCV 2026）** | SynLarge 12 数据集 / 330 万对 / 400k 步 | 部分（8/12 集） | **选为 base**：2026 最新且已跑通；协议差异用三档报告结构处理（见 §0.3） |

**因此：**

- 选 IGEV 系或 DEFOM → 我们的数字直接进 2026 年论文的同一张表（KITTI D1 / ETH3D BP-1 / Middlebury BP-2 / Booster BP-2），**可比性不需要额外论证**。
- 选 WAFT → 只能用 8 集跑约 3.3 的 D1，**没有任何已发表工作在这个配方下报过数**；只能靠榜单提交证明"整体不差"，但**模块消融永远无法与文献并列**。而模块创新恰恰靠消融立论。

---

## 2. 关键判据：canonical 协议可执行性 > 一切

这是本文件的核心论证，展开说清楚：

**WAFT 为什么出局（不是因为它不好，是因为它的协议我们跑不动）**

1. WAFT 论文的全部数字（KITTI D1 2.88、ETH3D BP-0.5 0.97）都建立在 SynLarge 12 数据集、330 万对、400k 步、batch 32 之上。
2. 我们盘上只有 8 集。少的那 5 集（`fsd` / `unrealstereo4k` / `wmgstereo` / `spring` / `tartanground`）里，`fsd` 是百万级的 FoundationStereo 数据集——**缺它，训练分布完全不同**。
3. WAFT 论文自己给的对照：同一架构**仅 SceneFlow 训练 → KITTI-15 D1 16.8、ETH3D BP-1 71.0**。说明这个架构对数据分布极敏感。
4. 结论：用 8 集跑 WAFT，得到的是一个**既不同于其论文、也没有任何文献先例**的配方。模块在这一配方下的改善，审稿人无法判断是"模块好"还是"数据补上了"。

**IGEV 系为什么入选**

1. canonical 协议就是 SceneFlow-only —— **盘上已有**，无需任何新数据。
2. 2026 年仍在被当作标准基线：PromptStereo（`2603.01650`）、GREATEN（`2604.09142`）、Rethinking（`2607.09284`）、2505.14414、WAVE-Stereo（`2607.13674`）都报 IGEV / Selective-IGEV 的 SceneFlow-only 数字。
3. Selective-Stereo 本身是**模块论文**（SRU + CSA 替换 ConvGRU），它的消融格式就是我们的模板；它的 "Universality"（换 backbone 仍有效）正好是我们把模块迁回 WAFT 时需要的证据形式。
4. 插入点是学界公认的：**ConvGRU 更新算子**。GMA（ICCV21）、SRU（CVPR24）、PRS/PRU（PromptStereo）、UGRSM（URS/TRUST-Stereo）全改在这里。

**测量灵敏度的额外好处**

| 基线 | KITTI-15 D1 | 一个 5% 相对改善 = | 可测性 |
|---|---|---|---|
| WAFT + 8 集（我们） | ≈3.3 | 0.17 点 | 边界，接近噪声 |
| IGEV SceneFlow-only | 5.14–5.7 | **0.26–0.29 点** | 明显超过噪声 |
| Selective-IGEV SceneFlow-only | 5.65 | 0.28 点 | 同上 |

基线越弱，剩余误差越多，bad@3 的统计方差越小，模块效应越容易显形。**这不是"想在弱基线上刷分"，而是"弱基线上才有可测的信号"。**

---

## 3. 候选打分（按"现代性"重新排序）

| 维度 | **WAFT-Stereo (ECCV26)** | PromptStereo (CVPR26) | DEFOM (2025) | IGEV (2023) |
|---|---|---|---|---|
| 论文年代 | **2026 ECCV** | 2026 CVPR | 2025 CVPR | **2023** |
| 代码/权重 | ✓ 官方 repo + HF 权重 | ✓ `Windsrain/PromptStereo`（43★） | ✓ | ✓ |
| 本地已跑通 | **✓（v11–v14、两权重、6.25h/40k）** | ✗ 需重建 | ✗ | ✗ |
| canonical 协议可执行 | 部分（8/12 集） | **✓ SceneFlow-only** | ✓ | ✓ |
| 插入点 | delta_proj / mask / 箱 | PRU（替换 GRU） | CCE/CFE/DI/SU | ConvGRU |
| 单次实验成本 | **40k 步 6.25 h（实测）** | 200k 步级 | 200k 步级 | 200k 步级 |
| 2026 活跃度 | ★★★（182★，2026-12 更新） | ★★ | ★★ | ★（老） |
| 与现有资产连续性 | **最高** | 低 | 中 | 低 |

**选 WAFT-Stereo**。唯一需要处理的是"canonical 协议只有 8/12 集"，用 §0.3 的三档结构解决，代价远小于换框架。

**PromptStereo 作为备选**的适用条件：如果团队愿意付"重建 + 200k 步级实验成本"，它提供完全可执行的 SceneFlow-only 协议与 CVPR 2026 的最新架构（PRU 用单目解码器替换 GRU）。这是唯一"既现代又协议完整"的选项。

**IGEV 降级**：只作为"历史下限行"，用来展示 2023→2026 的代差，不作 base、不作主对照。

## 4. 选定框架后，指标与评测标准自动确定

选 Selective-IGEV 即采用其 canonical 报告格式（与 2505.14414、DEFOM、PromptStereo 一致）：

### 4.1 训练

| 项 | 值 |
|---|---|
| 数据 | **SceneFlow**（FlyingThings + Monkaa + Driving，盘上已有） |
| 步数 | 200k（消融可用 100k，须注明） |
| batch | 8 |
| 裁剪 | 320×720（Selective-Stereo 用法） |
| LR | 2e-4，OneCycle |
| MAX_DISP | 192（**不是 800**，所以没有箱覆盖畸变问题） |
| 迭代 | 训练 22 / 推理 32（Selective-Stereo），或训练/推理 12（IGEV） |

### 4.2 评估集与指标（这就是"框架决定的指标"）

| 数据集 | 指标 | 区域 | 说明 |
|---|---|---|---|
| SceneFlow test | EPE | all | 域内 |
| KITTI 2012 | Out-2 / Out-3 / EPE | noc / all | |
| KITTI 2015 | **D1**（bg/fg/all）、bad@1/2/3、EPE | noc / all | D1 是主表指标 |
| ETH3D | **BP-1**（noc/all）、BP-2 | noc / all | `MAX_DISP=192` 下 ETH3D（视差 1.2–35.5）覆盖 ~8 个箱位，不再畸形 |
| Middlebury | BP-2、BP-4、RMSE | noc / all，F/H/Q 三档 | |
| Booster | BP-2/BP-3 | all / Trans / NonTrans | **盘上没有，暂缺**；缺失需在报告中声明 |
| 成本 | 参数量、MACs、延迟、显存峰值 | — | 与 Selective-Stereo 表同格式 |

### 4.3 判据

沿用基线文档的规则，但**主判据换成该框架的 canonical 指标**：

- **主 A**：KITTI-15 的 **bad@2 + D1**，以及 ETH3D **BP-1**（这三项是该框架论文必报项）
- **主 B**：Middlebury BP-2（F/H 两档）
- **机制**：WMG 留出 4 景的候选选对率 / 边界带（我们自己加的内部量）
- 门槛：改善 ≥ 2×MDE；合成涨真实降 = 负迁移 = 失败

**注意与上一版的差异**：不再以 WMG 边界带为"主 A"，因为主框架换了，canonical 指标是 KITTI/ETH3D/Middlebury。WMG 降为机制内部量。

---

## 5. M1–M4 在新框架上的插入点

| 模块 | IGEV / Selective-IGEV 上的插入点 | 对应原设计 |
|---|---|---|
| **M1 序关系融合** | 迭代 GRU 的输入拼接处（`corr`/`warp` 之外，加 2 个通道：序关系对齐图 + 不一致图） | 与 WAFT 的 `delta_proj` 同构 |
| **M2 边界侧别离散选择** | 迭代输出的最后一步之后、`context_upsample` 之前或之后；候选集来自低分辨率 disp 的 3×3 | 与 WAFT 的 `disp_up` 之后同构；IGEV 的 `context_upsample` 已是引导式上采样，插在其后更自然 |
| **M3 多范围候选** | 相关体/几何体的采样范围（IGEV 的 `corr_radius` 与 `n_gru_iters` 附近） | 与 WAFT 的 41 箱同构 |
| ~~M4 SRU 多频隐藏态~~ | **撤掉** | Selective-Stereo（`2403.00486`）已经用 SRU+CSA 占住这一格；在 IGEV 上重做就是复现它，在 Selective-IGEV 上叠加则增益与它不可分。**改为把 Selective-IGEV 作为参照行** |

**关键结论（修正）**：M4 撤掉。**Selective-Stereo 已经把"替换 ConvGRU 为多频门控单元"这一格占住**，我们再做一个 SRU 变体，要么是复现、要么增益与它不可分。保留 Selective-IGEV 作为**参照行**——如果我们的模块增益小于它，说明方向不如一个已发表的同族模块，那就该如实记录。

剩下的 M1/M2/M3 都与 SRU 正交，可以干净地加在 plain IGEV 上，单变量成立。

---

## 6. 与 WAFT 的关系：迁移验证

WAFT 不再是主框架，但保留两个用途：

1. **Universality 检验**：模块在 IGEV 上有效后，移植到 WAFT（DAv2-S + 8 集）跑一次，若仍有效 → 证明模块与骨干无关。这正是 Selective-Stereo 的做法（"applied to three representative methods"）。
2. **历史对照**：`experiments.md` 里的 3.20 / 3.34 / 3.60 保留为"我们自己的历史"，不与文献混比。

---

## 7. 代价与风险

| 项 | 代价 | 缓解 |
|---|---|---|
| 放弃 WAFT 代码资产 | 需重新熟悉 IGEV 代码（约 1–2 天） | IGEV 代码量小、社区成熟；M1/M2 的结构语义与 WAFT 一一对应 |
| 200k 步基线 | 估 10–14 h（待实测） | 消融可用 100k；且 200k 是一次性成本 |
| Booster 缺失 | 无法报非朗伯表面 | 报告中声明；或用 ETH3D/Middlebury 的困难区替代 |
| 换框架后与团队既有结论脱节 | v11–v14 的历史不能直接对比 | 明确记录"框架切换点"，两套结果分表 |

**风险清单**
1. IGEV 官方权重与代码是否可获取（`github.com/gangweiX/IGEV`，`github.com/WenxuanGuo/Selective-Stereo`）——需在集群确认可 clone。
2. 200k 步的真实耗时要实测，才能判断"每个模块一次实验"的现实成本。
3. `MAX_DISP=192` 下 KITTI 视差 >192 的像素如何处理（多数论文评估时截断或忽略）——需与文献一致，不能自定义。

---

## 8. 一句话

**选框架不是选"哪个模型强"，而是选"哪套协议我们能完整执行、且执行完的数字能和别人并排放"。WAFT 的协议需要 12 个我们拿不到的数据集，所以它的表里永远不会有我们的行；IGEV 系只要 SceneFlow，而 SceneFlow 就在盘上。**