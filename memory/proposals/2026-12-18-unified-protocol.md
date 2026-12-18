---
title: 统一训练与评测协议（2026-12-18 定版）
type: protocol
updated: 2026-12-18
status: active
author: designer
audience: agent
supersedes: 之前关于"对齐 WAFT 协议"的表述
---

# 统一协议

## 0. 一句话

**对内：八集 40k 的 B8 协议 + KITTI-15 训练划分 All D1（MDE=0.155），只做同口径单变量比较。对外：只认公开榜单提交。WAFT 论文的 SynLarge 12 集 / 400k 步协议我们不复现，也不拿自己的数字去和论文表比较。**

---

## 1. 为什么不能对齐 WAFT 的协议

WAFT 的数字（KITTI-15 D1 2.88、ETH3D BP-0.5 0.89 等）建立在：

- 12 个合成数据集、约 330 万对、400k 步、batch 32、LR 5e-4；
- `MAX_DISP=800`，41 箱间距 20 px。

我们只有 8 集（缺 fsd、unrealstereo4k、wmgstereo、spring、tartanground），训不到 400k 也不等于同一个配方。WAFT 论文 Table 4 自己报过：同一架构只用 SceneFlow 训练 → KITTI D1 16.8、ETH3D BP-1 71.0。这个架构对数据分布极敏感，换配方就不是同一个模型了。

所以我们采用一套自己的协议，**只用于内部筛选**，不用于对外结论。

---

## 2. 统一训练配置（所有模块实验相同）

| 项 | 值 |
|---|---|
| 架构 | WAFT-Stereo（warp-only），DAv2-S + LoRA r=8 / α=16，3 次 delta |
| 数据 | 八集：sceneflow / tartanair / crestereo / sintelstereo / vkitti2 / instereo2k / fallingthings / carlahighres |
| 步数 / LR / batch | 40,000 / 1e-4 OneCycle / 16 |
| 裁剪 | 480×640 |
| 损失 | `mixlap_40`，`GRADIENT_LOSS_WEIGHT=0` |
| `MAX_DISP` | 320（消融）；提交回 800 |
| 起点 | `ckpts/official/SynLarge/DAv2S-4.pth` |
| 精度 | bf16 |
| 单变量 | 一次只开一个 `WAFT.MODULE.*`（M1 / M2 / M3），其余全关 |

**基线 `B8`**：以上全部、无模块，40k 终值。权重 `ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth`。

---

## 3. 统一评测口径

### 3.1 内部主判据

| 项 | 值 |
|---|---|
| 数据集 | KITTI 2015 training 划分（200 对） |
| 区域 | **All**（`n_valid=18,375,136`） |
| 主指标 | **D1**（>3px 且 >5%）；副：bad@2、bad@3、EPE |
| 口径 | 像素加权；禁止 `GT<192` 掩码；`MAX_DISP=320` |
| B8 基线 | **D1 3.1863**、bad@2 6.032、bad@3 3.436、EPE |
| MDE | **0.155**（B8 换切片 A/B，σ=0.077；仅评估端） |
| 判 V2 阈值 | 改善 **≥ 2×MDE = 0.309** |

### 3.2 内部副判据

| 数据集 | 指标 | B8 |
|---|---|---|
| ETH3D training 27 景 | BP-1 all/noc | BP-1 **1.082**（all） |
| Things（训练内） | EPE | 1.148（>1.20 停训线） |

MiddEval3 的 F/H/Q 在盘上，但 S1 未评，暂无 B8 参照，等下一轮补。

### 3.3 三件不能做的事

1. **不与 official / v12 / R1 / R2 的数字直接比**：它们是 `MAX_DISP=800`、12 或 6 集、方案不同。之前写"B8 略好于官方 3.196"已撤回。它们的数只在 S1 作为历史基线保留，验证旧流程正常。
2. **不与任何论文表的数字比**：口径不同（数据、步数、MAX_DISP、区域都不同）。
3. **不以单 seed 的 < 2×MDE 改善结案为"有效"**。S2b（换 seed / 重评）没做前，只有"未检测到"。

---

## 4. 对外唯一出口：公开榜单

| 榜单 | 怎么交 | 指标 |
|---|---|---|
| KITTI 2015 test | 模块权重 → KITTI 3k 步微调（372×1240、batch 16、LR 1e-4）→ `submission.py` | D1-all |
| KITTI 2012 test | 同上 | Out-3 / Out-2 |
| ETH3D test | 零样本直接提交（不需要微调） | BP-0.5 / BP-1 / BP-2 |
| Middlebury | 按官方流程 | BP-2 / BP-4 / RMSE |

规则：**只有过 V2 的模块才允许提交**；提交时记录权重 hash 与配置名。榜单回来的数字才是可与 FoundationStereo（2.83）、WAFT-Stereo（测试榜 2.88）、PromptStereo 等并列的数字。

到现在为止：**没有提交过任何一次**，因为 M1 没过 V2，M2 在训。

---

## 5. 这一版的取舍和缺口

| 项 | 说明 |
|---|---|
| 取舍 | 放弃了与论文表直接对照，换来能用盘上数据独立跑完整闭环 |
| 代价 | 论文评审时，我们的正结果只能靠榜单证明，不能靠"在 WAFT 论文表里多一行" |
| 缺口 1 | S2b 未做：MDE 只估了评估端，训练端方差还未知；10k 好 40k 回吐已出现 3 次（R1、R2、M1） |
| 缺口 2 | WMG 留出 4 景缺数据，边界带指标没法算 |
| 缺口 3 | Middlebury 未进入 S1 |
| 时间轴 | B8 训完 12-12；M1 12-17 判负；M2 12-18 开训，10k 步看 V0/V1 |

---

## 6. 一句话给外部

如果最后要写"方法有效"，可写的最小完整话是：

> 在八集合成数据 40k 步的同一训练配方下，模块 X 相对 B8 使 KITTI-2015 训练划分 D1 从 3.186 降到 …（≥0.309）；在 KITTI 2015 test 榜单上 D1-all 为 …。

第二句必须由提交拿到，目前还没有。
