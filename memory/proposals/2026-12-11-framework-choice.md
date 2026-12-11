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

## 0. 结论

**主框架：IGEV（plain ConvGRU 版）。**
**对照行：Selective-IGEV**（作为"已发表的同族模块"参照，不作 base）。
**备选：DEFOM-Stereo（ViT-S）。**
**WAFT 降为"迁移验证目标"，不再作为主框架。**

> **host 细则（2026-12-11 追加）**：代码库用 Selective-Stereo 仓库（它同时维护 IGEV 与 RAFT 两条线），但**模型主体取其 IGEV 版、不启用 SRU**。Selective-IGEV 的 SRU+CSA 作为一条**参照行**保留在表里，用来证明"我们的模块增益 ≥ 一个已发表的同族模块增益"。
> **理由**：①plain IGEV 的 ConvGRU 是单点插入，我们的 M1/M2/M3 与 SRU 正交，不需要它的多频机制；②若以 Selective-IGEV 为 base，任何增益都会与 SRU 产生交互，归因不清；③Selective-Stereo 已经占住了"多频隐藏态"这一格，见 §5 对 M4 的处理。

理由一句话：**只有 IGEV 系与 DEFOM 的 canonical 训练协议（SceneFlow-only）我们能在盘上完整执行；WAFT 的 canonical 协议是 SynLarge 12 数据集 400k 步，我们执行不了，因此我们的数字永远无法与它的论文表并列。**

---

## 1. 为什么"框架决定指标"这个逻辑成立

每个框架的论文自带一套**canonical 协议**：固定训练数据 → 固定训练步数 → 固定评估集与指标 → 固定报告格式。选框架等于选协议，协议定下来，指标与评测标准自动确定。

| 框架 | canonical 训练数据 | 我们能否执行 | 后果 |
|---|---|---|---|
| RAFT-Stereo | SceneFlow | ✓ | 可执行，但太弱（5.3M），2026 已不作竞赛性 host |
| **IGEV / Selective-IGEV** | **SceneFlow** | **✓（sceneflow 在盘）** | **可执行，且是 2026 论文的标准基线** |
| **DEFOM** | **SceneFlow（200k）** | **✓** | 可执行，ViT 系，与我们的 DAv2 经验相近 |
| FoundationStereo | FSD 100 万对 | ✗ | 不可执行 |
| MonSter++ | FTS 约 200 万对 | ✗ | 不可执行 |
| **WAFT** | **SynLarge 12 数据集 / 330 万对 / 400k 步** | **✗** | **不可执行** |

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

## 3. 三候选打分

| 维度 | Selective-IGEV | DEFOM ViT-S | WAFT（8 集） |
|---|---|---|---|
| 协议可执行（盘上数据） | ✓ SceneFlow | ✓ SceneFlow | ✗ 缺 5 集 |
| 指标可直接并列文献 | ✓ 2026 大量论文 | ✓ 2025 CVPR | ✗ 无先例 |
| 测量灵敏度（headroom） | 高（D1 5.65） | 高（D1 5.29） | 低（D1 3.3） |
| 插入点清晰度 | ★★★ ConvGRU | ★★ 四模块（CCE/CFE/DI/SU） | ★★ delta_proj / mask |
| 参数量 | 13.1M | 18.5M | 55M 可训 |
| 单次实验成本 | 200k 步（待测，估 10–14 h 4×A100） | 200k 步（同上） | **40k 步 6.25 h（实测）** |
| 2026 活跃度 | ★★★ | ★★ | ★★ |
| 与现有资产连续性 | 低（新代码） | 中（RAFT 系） | **高** |

**唯一让 WAFT 领先的一列是"实验成本"和"连续性"。但这两个优势无法弥补"协议不可执行 + 数字不可比"。**

**为什么不用 DEFOM 作主框架**：它的四个模块（CCE/CFE/DI/SU）耦合较紧，插入一个外来模块时难以归因；而 IGEV 的 ConvGRU 是单点、干净。DEFOM 保留为**备选**——如果后续模块必须依赖单目深度先验（M1 属此类），DEFOM 的整合度更高。

---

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