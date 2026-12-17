---
title: 当前计划与执行
type: plan
updated: 2026-12-18
note: 以 MASTER-PLAN.md 为准。主线 B8 + M1/M2/M3。
status: active
audience: agent
---

> **权威来源是 `memory/MASTER-PLAN.md`。** 与本文冲突时以总纲为准。U0–U2 已并入 M1/M2 的验收，不再单独开线。

# 当前计划与执行

## 正在做

**S5 训 M2**（几何边界离散选择）。M1 已 `m1_fail_v2`，对照仍是 B8。规格：`memory/proposals/2026-12-18-module-redesign.md`。不要重训 M1，不要开 M3，不要 scancel。

占卡：`264843` gpu01 训 M2。继任 `270460` 排队。

## 主线

`B8` = 八集 + `GRADIENT_LOSS_WEIGHT=0` + 40k 步；消融 `MAX_DISP=320`，提交回 800。对照永远是 B8 或上一档通过者，不是官方裸权重。

模块顺序：**M1 序关系融合 → M2 边界侧别离散选择 → M3 多范围候选**。一次一个。1 万步判生死。

## 执行序列

| 步 | 状态 |
| --- | --- |
| S0 停线归档 | 完成 |
| S1 基线数字表 official / v12 / R1 / R2 | 完成，门禁通过 |
| S2 MDE | 完成。KITTI D1 MDE=0.155；ETH3D 被换分块拉爆，不作门禁 |
| S3 训练 B8 | 完成。S1 同口径全表已补（Dmax=320） |
| S4 M1 | 完成评测。1 万步最好但仍 **< MDE**，V2 失败；4 万步 KITTI 差于 B8 |
| S5 M2 | 训练中：离散选择 + 几何边门控 + 边界 CE。1 万步看 V0/V1 |
| S6 M3 | 未开 |
| S7 KITTI 3k 微调提榜 | 仅 V2 通过者 |

## 已知缺口（总纲 §9）

- R1 / R2 已有：八集微调；R2 是同构蒸馏。KITTI-15 训练划分 D1 见 `experiments.md`。ETH3D 尚未按总纲细指标补评，这是 S1。
- v12 只剩 `step_040000.pth`，1/2/3 万步 checkpoint **不在**。
- `WMGStereo` 本地没有，S1 的 WMG 行记为缺数据，不阻塞 KITTI/ETH3D/Middlebury。
- 不得 SceneFlow-only 预训练。
- 不得在微调过的划分上引用指标当榜单。

## 不要自动开

不要续 v14。不要重开尺子/GMA/DA3+缝合从零。不要缝代价体。不要在没过 V2 时做 KITTI 提榜。
