---
title: 模块级训练与验证协议 v2（定版）
type: protocol
updated: 2026-12-11
status: final
author: designer
audience: agent
supersedes: proposals/2026-12-11-protocol-module-eval.md 的数据清单部分
applies_to: proposals/2026-12-11-plan-v4-modules.md 的 M1–M4
---

# 模块级训练与验证协议 v2

## 0. 上一版的两处数据假设是错的

| 我写的 | 实际 | 影响 |
|---|---|---|
| "需新增下载约 4.5 GB（KITTI + Middlebury + Booster）" | **KITTI 2012/2015 训练划分、ETH3D（27 景 + GT + testing）、Middlebury（MiddEval3 F/H/Q + GT、2014、2021）都已在盘** | **零新增下载**；协议可以立刻跑 |
| "训练只有 v12 六集" | 还有 **R1 / R2 八集**（在前六集基础上加 `fallingthings`、`carlahighres`） | 基线可能不是 v12，而是 R1/R2；"覆盖假设"可能已被 R1/R2 部分回答 |

**唯一缺口**：Booster 不在清单里。按"暂不可用"处理（见 §5.3），M1 与文献的对齐范围相应缩小。

**三个榜单（ETH3D testing / Middlebury / KITTI testing）均已确认可提交**——这是本协议能够留在现有代码上、不必搬去 IGEV 的前提。

---

## 1. 数据盘点（你的实际资产）

### 1.1 训练集

| 数据集 | 内容 | v12（6 集） | R1 / R2（8 集） |
|---|---|---|---|
| sceneflow | FlyingThings + Monkaa + Driving | ✓ | ✓ |
| tartanair | 17 个场景 | ✓ | ✓ |
| crestereo | hole / reflective / shapenet / tree | ✓ | ✓ |
| sintelstereo | training，clean / final | ✓ | ✓ |
| vkitti2 | Scene01/02/06/18/20 | ✓ | ✓ |
| instereo2k | part1–5 + test | ✓ | ✓ |
| fallingthings | fat mixed + single | ✗ | ✓ |
| carlahighres | HR-VS carla-highres/trainingF | ✗ | ✓ |

### 1.2 评测集（都在盘、可评、当前不参与训练）

| 数据集 | 可用内容 | 用途 | 对应文献口径 |
|---|---|---|---|
| KITTI 2012 / 2015 | **训练划分**（2015 左图 200 对） | 零样本，**快迭代主指标** | D1 bg/fg/all（Selective-Stereo、2505.14414） |
| ETH3D | 训练 27 景 + GT + **testing** | 27 景做快迭代；testing 可提交 | BP-1 all/noc + 榜单 BP-0.5/1/2 |
| Middlebury | **MiddEval3 F/H/Q + GT**，另有 2014、2021 | 分辨率行为、室内 | BP-2/4 + RMSE，按 F/H/Q 三档报（DEFOM 口径） |
| WMGStereo | 30 景稠密合成 GT + 分割 | **机制验证**（M2 的候选选对率、边界带） | 非文献口径，仅内部 |
| Booster | **待确认** | 非朗伯表面（M1 主战场） | BP-2/3/5，all/Trans/NonTrans |

---

## 2. 这改变了两个结论

### 2.1 不必搬去 IGEV 架构

上一版我建议"在 IGEV 上做模块"，核心理由是"在私有基线上自比无法与文献对比"。**但既然 ETH3D testing、Middlebury（含 2021）、KITTI 都在盘，你可以直接拿到公开榜单口径的数字。**

这意味着：
- **可以留在现有 WAFT/DAv2 代码上做模块**，不必放弃已投入的代码资产；
- 外部可比性由**榜单提交**提供（ETH3D test BP-0.5/1/2、Middlebury、KITTI test），而不是靠复现 SceneFlow-only 协议；
- 内部快迭代由 KITTI 训练划分 + ETH3D 27 景提供。

**修正后的建议：留在现有代码，用"训练划分快迭代 + 榜单做外部锚点"的两层结构。**

### 2.2 基线可能是 R1/R2 而不是 v12

R1/R2 已经是 8 集，比 v12 的 6 集更接近学术配方。如果 R1/R2 的 KITTI/ETH3D 明显优于 v12，那么：
- "覆盖假设"已被部分验证，不必再单独跑"逐个加回数据集"；
- **模块的对照基线应改为 R1 或 R2**，因为基线越接近学术区间，模块效应越可信。

**这取决于 R1/R2 的数字——见第 5 节待确认项。**

---

## 3. 训练配方

| 项 | 值 | 说明 |
|---|---|---|
| 训练集 | **v12 六集或 R1/R2 八集，二选一（由 R1/R2 数字定）** | 已全部在盘，零新增下载 |
| 步数 | 40,000 | 沿用；**强制在 10,000 步看 V0-3 + V1** |
| LR / batch / 裁剪 | 1e-4 / 16 / 480×640 | 与 v12 完全一致，保证单变量 |
| 损失 | `mixlap_40`（MoL） | 不改；WAFT 消融：MoL→L1 误差 +65% |
| `GRADIENT_LOSS_WEIGHT` | **0（当前默认 0.5，所有 configs 未设置）** | 必须重跑一次 grad=0 基线，否则与旧 v12/R1/R2 不可比 |
| 精度 | bf16 | 与现有一致 |

**基线命名约定**（避免后续混乱）：
- `B6` = 六集 + grad=0
- `B8` = 八集 + grad=0
- 旧 v12 / R1 / R2 只在"历史对照"里引用，不再作为模块判定的对照

---

## 4. 评估协议（三层）

### 第 1 层：快迭代（每次 1 万步都跑）

| 数据集 | 指标 | 区域 | 耗时 |
|---|---|---|---|
| KITTI 2015 训练划分（200 对） | D1、bad@3、EPE | bg / fg / all | 分钟级 |
| KITTI 2012 训练划分（194 对） | Out-2、Out-3、EPE | noc / all | 分钟级 |
| ETH3D 训练 27 景 | BP-1、EPE | noc / all | 分钟级 |
| WMGStereo 留出 4 景 | **边界带 bad@3、平坦区 bad@3、候选选对率** | 稠密 GT | 分钟级 |

### 第 2 层：完整报告（每个模块最终一次）

| 数据集 | 指标 | 区域 |
|---|---|---|
| Middlebury **F / H / Q 三档** | BP-2、BP-4、RMSE | noc / all |
| Middlebury 2021 | BP-2 | all |
| ETH3D 训练 27 景 | BP-0.5、BP-1、BP-2 | noc / all |
| KITTI 12/15 | D1 / Out-x | bg / fg / all |
| Booster（若有） | BP-2/3/5 | all / Trans / NonTrans |
| 全部 | EPE | 同上 |

**Middlebury 三档分辨率是有价值的**：DEFOM 靠这个展示"低分辨率预训练也能处理高分辨率"；M1/M2 都在 1/2 分辨率工作，F（全分辨率）与 Q（1/4）的差距就是"上采样与分辨率"效应的直接体现。

### 第 3 层：外部锚点（只在模块通过 V2 后做一次）

| 提交 | 得到什么 | 用途 |
|---|---|---|
| ETH3D testing → 榜单 | BP-0.5 / BP-1 / BP-2（noc/all） | 与 WAFT-Stereo、FoundationStereo、MonSter++ 的**同榜**数字直接比 |
| Middlebury 榜单 | BP-2/4、RMSE | 同上 |
| KITTI 2015 testing | D1-all | 同上 |

**这一层是"不必搬去 IGEV"的关键**：它提供同榜可比性，而成本只是提交。

### 三条禁用规则（照 2505.14414）

1. 禁止 `GT < 192` 掩码；若历史实现有，需显式声明并给去掉后的数字。
2. 以 **All** 为主，Noc/Occ 为辅；不得只报 Noc。
3. 每个数字必须附有效像素数。

---

## 5. 决策记录（已定，不再讨论）

### 5.1 训练配置：**八集（B8）+ grad=0，40k 步**

| 项 | 决定 | 理由 |
|---|---|---|
| 训练集 | 八集：sceneflow / tartanair / crestereo / sintelstereo / vkitti2 / instereo2k / **fallingthings** / **carlahighres** | 盘上可用的最大覆盖；八集比六集更接近文献配方，基线更可信 |
| `GRADIENT_LOSS_WEIGHT` | **0** | 当前默认 0.5 且所有 configs 未设置，对边界带是无差别压制；M1/M2 都需要边界带保留梯度 |
| 步数 / LR / batch / 裁剪 | 40k / 1e-4 / 16 / 480×640 | 与 v12 一致，保证单变量 |

**基线复用规则**：
- 若 **R1 或 R2 本身就是"八集 + 无新模块"**，直接复用其权重，只补一次 `grad=0`（≈6 h）；
- 若 R1/R2 都带模块，则新跑一次 `B8`（八集 + grad=0，≈6 h）。
- 旧 v12（六集，3.34/3.60）与 R1/R2 的既有结果**只作历史对照**，不参与模块判定。

### 5.2 主判据改为 **BP-0.5 / BP-1**，KITTI D1 降级

这是本次最重要的调整。

| 判据层级 | 指标 | 为什么 |
|---|---|---|
| **主（内部快迭代）** | ETH3D 27 景 **BP-0.5、BP-1**（noc/all） | 0.5 px 阈值是亚像素级，对边界/精度类模块敏感；D1 的 3 px 阈值会把效应吃掉 |
| **主（外部锚点）** | **ETH3D testing 的 BP-0.5**（榜单） | 与 WAFT-Stereo（DAv2L：0.97 all / 0.89 noc）、FoundationStereo、MonSter++ **同榜**；且由服务器计算，无需本地 GT |
| 辅 | Middlebury F/H/Q 的 BP-2/BP-4 + RMSE | 三档分辨率直接反映"1/2 分辨率 + 上采样"的效应 |
| 辅 | KITTI 12/15 的 D1 / Out-x | **只报告，不用于判定**。稀疏 GT + 200 张图 + 3 px 阈值，分辨不出 0.1 点 |
| 机制 | WMG 留出 4 景：边界带 bad@3、平坦区 bad@3、候选选对率 | 稠密 GT，唯一能算边界带贡献的地方 |

**一句话**：以后说"模块有效"，指的是 **ETH3D BP-0.5 或 BP-1 改善 ≥2×MDE**，而不是 KITTI D1 掉了 0.05。

### 5.3 Booster 按"暂不可用"处理

- M1 与 `2505.14414` 的对齐范围**缩小为它表格里的 Midd-H / ETH3D / KITTI 三列**，放弃 Booster 的 Trans/NonTrans 拆列。
- 若后续 Booster 到位，作为**补充验证**加入，不改变主判据。
- 这意味着 M1 的预期收益要对齐"非 Booster"的量级（该论文在 Booster 上收益最大，Midd/ETH3D 上的相对增益较小），**不能直接引用 4.18→2.26 作为 Midd/ETH3D 的预期**。

### 5.4 提交时机

- **只在模块通过 V2 后提交一次**，不逐 checkpoint 提交。
- 每次提交记录：提交日期、权重 hash、训练配置名（B8+M1 等）、榜单返回的全部指标。
- 目的：避免滥提交，且保证每个榜单数字都能追溯到唯一一个权重。

## 6. 防"无意义验证"的四条硬规则（不变）

1. 一次只改一个模块，只与"上一档通过者"比。
2. 1 万步必须看 V0-3（是否启用）+ V1（机制中间量），不通过即停。
3. 任何"改善"须 ≥ 2×MDE；MDE 未估前结论只写"未检测到"。
4. 合成涨、真实降 = 负迁移 = 失败，不得以合成指标结案。

---

## 7. 新增的一条：预算是明确的

| 项 | 数量 |
|---|---|
| 必需的新训练 | **1 次**：`B6` 或 `B8` 的 grad=0 基线（≈6 h） |
| 每个模块 | 4 万步（≈6 h），10k 步判一次 |
| 快迭代评估 | 每 1 万步一次（分钟级） |
| 外部提交 | 每个通过 V2 的模块 1 次 |

**换句话说：从今天到第一个模块出判定，最坏情况 12 小时算力**（基线 6 h + 模块 6 h）。这个量级不需要申请大机时。