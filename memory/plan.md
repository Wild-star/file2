---
title: 当前计划与执行
type: plan
updated: 2026-12-11
note: 以 MASTER-PLAN.md 为准。主线 B8 + M1/M2/M3。
status: active
audience: agent
---

> **权威来源是 `memory/MASTER-PLAN.md`。** 与本文冲突时以总纲为准。U0–U2 已并入 M1/M2 的验收，不再单独开线。

# 当前计划与执行

## 正在做

**S1** 基线数字表：official / v12 / R1 / R2。占卡 `264842` 留给新主线，继任 `264843` 继续排队。不要 scancel 这两份。

S0 已完成：活代码只留 warp-only WAFT（encoder → bins → 3× warp delta → convex upsample）。GMA / scale / stitch / fusion / AdaBins / DA3 / 蒸馏已移出 `algorithms/waft.py` 与 `model/`，配置与脚本进 `archive/closed-lines/`。未实现 M1/M2/M3。

## 主线

`B8` = 八集 + `GRADIENT_LOSS_WEIGHT=0` + 40k 步；消融 `MAX_DISP=320`，提交回 800。对照永远是 B8 或上一档通过者，不是官方裸权重。

模块顺序：**M1 序关系融合 → M2 边界侧别离散选择 → M3 多范围候选**。一次一个。1 万步判生死。

## 执行序列

| 步 | 状态 |
| --- | --- |
| S0 停线归档 | 完成：活代码已剔除闭线路 |
| S1 基线数字表 official / v12 / R1 / R2 | 进行中（YAML 已修好，正在评官方权重） |
| S2 MDE | 待 S1 |
| S3 训练 B8 | 待门禁 |
| S4–S6 M1/M2/M3 | 串行 |
| S7 KITTI 3k 微调提榜 | 仅 V2 通过者 |

## 已知缺口（总纲 §9）

- R1 / R2 已有：八集微调；R2 是同构蒸馏。KITTI-15 训练划分 D1 见 `experiments.md`。ETH3D 尚未按总纲细指标补评，这是 S1。
- v12 只剩 `step_040000.pth`，1/2/3 万步 checkpoint **不在**。
- `WMGStereo` 本地没有，S1 的 WMG 行记为缺数据，不阻塞 KITTI/ETH3D/Middlebury。
- 不得 SceneFlow-only 预训练。
- 不得在微调过的划分上引用指标当榜单。

## 不要自动开

不要续 v14。不要重开尺子/GMA/DA3+缝合从零。不要缝代价体。不要在没过 V2 时做 KITTI 提榜。
