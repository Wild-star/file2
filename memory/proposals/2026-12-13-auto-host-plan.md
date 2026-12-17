---
title: 主线自动托管计划 v2
type: spec
updated: 2026-12-13
status: active
author: remote
audience: agent
read_with: memory/MASTER-PLAN.md
---

# 主线自动托管计划 v2

权威仍是 `MASTER-PLAN.md`。上一版托管在 M1 4 万步后退出，且用 `MAX_DISP=800` 评了 B8，那组 D1≈69 **作废**。本计划从当前盘面接着跑，**只评测、不算新模块训练**，直到人工确认 V2。

## 0. 盘面（进入托管时）

| 项 | 状态 |
| --- | --- |
| B8 4 万步 | 有。训练内 Things 1.148 / KITTI D1 3.186 |
| M1 1/2/3/4 万步 | 都有。1 万步 KITTI D1 **3.126** 最好；4 万步 3.229 差于 B8 |
| `264842` | 已结束 |
| `264843` | `PD`（QOS）。**不要 scancel**，也不要再交第二份 4 卡 |
| 旧 `s1-b8.out` | 无效（800 评 320 模型） |
| M2/M3 代码 | 未实现。打开会拒绝 |
| WMG | 仍缺，S2 第三个数记缺 |

## 1. 硬约束（托管必须遵守）

1. 一次只占用一份正在 `R` 的 `a100-hold`，`srun --overlap`。没有 `R` 就睡，不自己 `sbatch` 第二份。
2. 不 scancel 任何作业（含别人的 Notebook、`264843`）。
3. **不重训 B8，不重训 M1，不开 M2/M3，不 KITTI 提榜。**
4. 评 B8/M1 必须 `MAX_DISP=320`。评官方/v12 才用 800。
5. 评 M1 权重必须 `WAFT.MODULE.M1=True`。
6. 禁止 `GT<192`。报 All + `n_valid`。
7. 改善必须带 MDE 倍数。没有 S2 不出 V2 结论。
8. 空闲 4 卡只用于本计划队列，不跑 v14/尺子/DA3。

## 2. 状态机（有卡就按序做，做完打标）

标记目录：`logs/mainline/`。已有 `b8_s1.done`（作废口径）和 `m1.done`。v2 用新标，旧标不作为跳过条件。

```
WAIT_HOLD
  → 直到 squeue 里 a100-hold 为 R
H1  评 B8 40k     configs/eval/s1-dmax320.yaml
H2  评 M1 10k     configs/eval/s1-dmax320-m1.yaml
H3  评 M1 40k     同上
H4  S2 MDE        同一 B8 权重，s2-mde-a.yaml 与 s2-mde-b.yaml 各一次
H5  写表 + 自动判定（见 §3）
  → 停。登录节点进程退出或只 wait；占卡作业自己 sleep
```

每步成功才 `touch logs/mainline/h1.done` … `h5.done`。失败重试该步，不跳。

预计占卡时间：H1–H3 各约 10–15 分钟，H4 两次约 15 分钟，合计 **<1.5 h**。`264843` 一旦 `R` 足够。

## 3. H5 自动判定（不许人在场）

用 **H1/H2 的 KITTI-15 All D1** 与 **训练内 Things EPE**（Things 训练评已经合法）。

S2：对 B8 的 KITTI D1、ETH3D bad@1.0（BP-1）在切片 A/B 上取样本标准差 σ。  
`MDE = 2σ`。WMG 行写 `missing`。

| 条件 | 动作 |
| --- | --- |
| M1@10k 的 KITTI D1 改善 **≥ MDE**，且 Things 不差于 B8（同号或持平） | 记 `m1_10k_v2_candidate`。**仍不算过 V2**：V1 序一致率未测 |
| M1@40k 的 KITTI D1 差于 B8 | 记 4 万步为负，**不以 4 万步当方法** |
| 改善 < MDE | 记 `m1_fail_v2`，M1 结案为未检出 |
| 任何一步非有限 / 评测 exit≠0 | 停，不进入下一模块 |

**无论哪种结果，都不要自动开 M2。** V1（序关系一致率相对 B8 +5 点）要另写诊断，不算进这轮 GPU 队列的硬依赖，以免再次空转。

## 4. 明确不自动做

| 不做 | 原因 |
| --- | --- |
| 再训 M1 到 4 万或从 1 万续 | 已经证明续训回吐；候选是 **step_010000** |
| 开 M2/M3 | 代码未实现；V2 未正式过 |
| 用 `s1-baseline.yaml` 评 B8/M1 | Dmax 不匹配 |
| 再交一份 `a100-hold` | `264843` 已在排，再交只会顶 QOS |
| scancel Notebook | 不是我们的卡，且会误伤 |
| SceneFlow-only / KITTI 标签微调提榜 | 总纲禁止 |

## 5. 进程与故障

- 入口：`scripts/run_mainline_host_v2.sh`（login 常驻）。
- 有 `R` 的 hold 才 `srun`。没有则每 60 s 查一次。
- 已有 `main.py --num-gpus 4` 则等，避免双开。
- hold 被收：下一步等下一张 `R`。H1–H4 是纯 eval，不必 resume 权重。
- 日志：`logs/waft-host-v2.out`；各评测 `logs/eval-<tag>.out`。

## 6. 做完之后人要看的三行

1. B8 vs M1@10k vs M1@40k 的 KITTI D1 / bad@2 / ETH3D BP-1（All，含 n_valid）。
2. `MDE` 两个数：KITTI D1 的 2σ、ETH3D BP-1 的 2σ。
3. 判定文件：`logs/mainline/h5.verdict`（`candidate` / `fail` / `error`）。
