---
title: 实验记忆索引
type: index
updated: 2026-12-11
status: active
audience: agent
---

# 实验记忆

## 先读这一份

**`MASTER-PLAN.md` 是总纲**：停线、归档、健康主线（B8 + M1/M2/M3）、执行序列 S0–S7、验收口径、不做清单。冲突时以总纲为准。

> **协作方式**：训练与评估在远程服务器执行。文档必须写到远程不必回问即可完成（命令、路径、输出格式、验收口径）。

给后续 agent 读取。不要把这里的结论改成「还没做对照」。

| 文件 | 何时读 |
| --- | --- |
| `MASTER-PLAN.md` | **当前主线**。先做 §1 停线再按 §4 |
| `plan.md` | 远程正在跑哪一步 |
| `decisions.md` | 一条线能不能继续 |
| `experiments.md` | 已经测过的数字 |
| `proposals/2026-12-11-baseline-decision.md` | B8 基线与 S1 schema |
| `proposals/2026-12-11-plan-v4-modules.md` | M1/M2/M3 设计 |
| `proposals/2026-12-11-two-stage-protocol.md` | 先训后微调协议 |
| `proposals/2026-12-11-module-directions-crossdomain.md` | **五个模块方向（跨域）**：A 可学习 warp 残差校正 / E 自适应步长 / C 点式边界细化 / B 序关系融合 / D token 动态计算 |
| `proposals/2026-12-11-status-and-direction.md` | R2 终值与口径备忘 |
| `research/2026-11-29-upsample-u-result.md` | U0–U2 已测，并入 M1/M2 验收 |
| `research/2026-12-11-stereo-sota-2025-2026.md` | 2025–2026 分协议指标表 |
| `proposals/2026-12-11-plan-v3-core-bet.md` | 主线已作废（非模块级） |

当前状态：按总纲执行 S0→S1。活代码已剔除闭线路。R2 朴素蒸馏已认输，数字仍作 S1 对照。v14/v13/v11 归档不删。对照将换成 B8；B8 训完之前，历史对照仍是 v12。
