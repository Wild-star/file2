---
title: 模块级训练与验证协议 v2（按实际数据资产重写）
type: protocol
updated: 2026-12-11
status: active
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

**唯一疑似缺口**：**Booster 未出现在你列的清单里**。而 `2505.14414` 的主战场就是 Booster（透明/镜面），M1 的文献数字（EPE 4.18→2.26）全部来自它。这一点必须确认。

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

## 5. 待确认（这三项决定协议能否定版）

| # | 问题 | 为什么阻塞 |
|---|---|---|
| 1 | **R1、R2 分别是什么配置？差在哪？KITTI-15 D1 / ETH3D BP-1 是多少？** | 决定模块基线用 B6 还是 B8；若 R1/R2 已显著优于 v12，"覆盖假设"就已有答案，不必再跑 |
| 2 | **Booster 有没有？** | M1 的文献数字（Booster EPE 4.18→2.26）全在这个集上；没有它，M1 无法与 2505.14414 对齐，只能退到 Midd/ETH3D |
| 3 | ETH3D testing / Middlebury / KITTI testing 能否实际提交（网络、账号）？ | 决定第 3 层外部锚点是否可行；若不能提交，就只能报训练划分，可比性下降一档 |

---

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