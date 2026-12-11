---
title: 实验记忆索引
type: index
updated: 2026-11-27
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
| `research/2026-11-27-upsample-bound.md` | 改上采样或梯度损失之前。先做 U0–U2 |
| `proposals/2026-11-27-execution-plan-v2.md` | 读数、噪声底、v14 三分支、覆盖与蒸馏 |
| `research/2026-11-27-verification-round2.md` | 论文编号和 FoundationStereo 口径更正 |
| `research/2026-12-11-stereo-sota-2025-2026.md` | 2025–2026 现状与分协议指标表（2027 年 arXiv 为零） |
| `proposals/2026-12-11-plan-v4-modules.md` | **当前主线**：M1 序关系融合 / M2 边界侧别离散选择 / M3 多范围候选 / M4 SRU；含五档验证门禁 |
| `proposals/2026-12-11-protocol-module-eval-v2.md` | **训练与验证协议 v2（当前有效）**：按实际数据资产重写，零新增下载，三层评估含榜单锚点 |
| `proposals/2026-12-11-baseline-decision.md` | **基线选定**：B8（八集+grad=0）；含 ETH3D 不可作主判据的实测证据与指标层级修订 |
| `proposals/2026-12-11-protocol-module-eval.md` | 协议 v1，数据清单部分已被 v2 取代 |
| `proposals/2026-12-11-plan-v3-core-bet.md` | 主线已作废（非模块级）；仅保留骨干成本核算与数据侧旁证 |

当前状态：v14 有界尺度场正在训练。对照固定为 v12。下一次评测先做凸上采样的 U0–U2，不改代码。尺子、GMA、代价体、左右互查已经结案，但 0.02 个百分点的差别在噪声底出来之前只记为「未检测到」。
