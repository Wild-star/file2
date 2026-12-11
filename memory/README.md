---
title: 实验记忆索引
type: index
updated: 2026-12-11
status: active
audience: agent
---

# 实验记忆

给后续 agent 读取。先读本页，再按任务打开对应文件。不要把这里的结论改成「还没做对照」。

| 文件 | 何时读 |
| --- | --- |
| `decisions.md` | 判断一条线能不能继续、能不能和官方裸权重比 |
| `experiments.md` | 需要已经测过的数字 |
| `plan.md` | 当前在跑什么、下一刀做什么、怎样算结束 |
| `proposals/2026-12-11-status-and-direction.md` | **当前进度与方向**。R2 终值、口径、叙事分叉、下一刀 |
| `proposals/2026-12-10-next-solution.md` | S0→S1→S2 单因子顺序。S1 已跑完认输 |
| `proposals/2026-11-27-stitching-spec-v1.md` | 模块缝合规格，取代 model-design-v1 冲突部分 |
| `proposals/2026-11-27-model-design-v1.md` | 整体模块设计 v1，顶部有更正块 |
| `research/2026-11-29-upsample-u-result.md` | U0–U2 已测。上采样没有放大误差 |
| `proposals/2026-11-27-execution-plan-v2.md` | 读数、噪声底、覆盖与蒸馏 |
| `research/2026-11-27-verification-round2.md` | 论文编号和 FoundationStereo 口径更正 |

当前状态：R2 同构蒸馏已跑完并认输。Things EPE 0.879 最好，KITTI D1 3.355 未过 v12（3.343）。S0 已完成。对照仍是 v12。朴素全像素蒸馏暂停。下一刀需点头，见 `proposals/2026-12-11-status-and-direction.md`。
