---
title: 模块训练执行规格（B8 → M1 → M2 → M3）
type: spec
updated: 2026-12-11
status: active
author: remote
audience: agent
read_with: memory/MASTER-PLAN.md
---

# 模块训练执行规格

总纲权威：`memory/MASTER-PLAN.md`。本文只写远程可执行细节。一次只开一个 `WAFT.MODULE.*`。

## 0. 门禁现状（2026-12-11）

S1 已过：KITTI-15 training **All** D1（`n_valid=18375136`）

| 权重 | D1 | 门禁 |
| --- | ---: | --- |
| official | 3.1962 | 3.20±0.03 通过 |
| v12 40k | 3.3432 | 3.34±0.03 通过 |

S3 正在训 B8。**在 `ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth` 出现之前，禁止启动 M1。**

## 1. 不变项（抄总纲 §3.1）

- DAv2-S + LoRA r8/α16，3 次 delta
- 八集，40k，lr 1e-4，batch 16，480×640，`mixlap_40`，`GRADIENT_LOSS_WEIGHT=0`
- 消融 `MAX_DISP=320`，提交回 800
- 对照 = B8 或上一档通过者，不是官方裸权重
- 1 万步 Things EPE>1.20 停；V0-3 / V1 不过停，不跑满 4 万

## 2. 配置与脚本

| 步 | 配置 | 脚本 | 何时开 |
| --- | --- | --- | --- |
| S3 B8 | `configs/SynLarge/DAv2S-4-b8.yaml` | `scripts/run_b8_pipeline.sh` | 已开，占卡 264842 |
| S4 M1 | `configs/SynLarge/DAv2S-4-m1.yaml` | `scripts/run_module_pipeline.sh m1` | B8 4 万步 + V0 |
| S5 M2 | `configs/SynLarge/DAv2S-4-m2.yaml` | 同上 `m2` | M1 过 V2；代码未实现则拒绝 |
| S6 M3 | `configs/SynLarge/DAv2S-4-m3.yaml` | 同上 `m3` | 同上 |

开关：`WAFT.MODULE.M1/M2/M3`，默认全关 = 与 B8 同图。开两个会 `ValueError`。

## 3. M1 实现（已进活代码，默认关）

- 插入：`algorithms/waft.py` 的 `delta_proj` 输入 +2
- 通道：`rhat`（8×8 窗最小二乘把单目相对深度贴到当前视差）、`inconsist`（序不一致比例）
- 单目：仅 M1 打开时 DAv2 `return_depth`；相对量用 `1/(depth+ε)` 使近处为大，与视差同序
- 第 0 步：新列权重零初始化；从 B8 加载时把 145 列拷进 147 列、末 2 列清零
- 无新损失；日志键 `m1_agree`（V1：相对 B8 +5 点）
- bf16 下对齐在 fp32 里算

## 4. 1 万步判生死

1. V0-1：`scripts/check_module_v0.py`（扩列恒等 + 序通道形状）
2. V0-2：1 万步内非有限次数 = 0（`main.py` 已杀）
3. V0-3：训练末 `m1_agree` 所对应的门控——M1 无显式门，改看新列梯度是否非零、以及改变输出像素占比（B8 前向差 >1% 的像素）
4. V1：`m1_agree` 相对 B8 同口径 +5 点
5. Things EPE>1.20 → 配置已杀

## 5. M2 / M3（只占位）

- M2 插入：`disp_up` 之后；K=9 候选 + 保持；自退火门 `g=p_edge max(0,c-1/K)`；CE 监督最近候选；只在合成边界带
- M3 插入：`_bin_centers` + `prop_bins_head` 细集 21 箱，输出层零初始化
- 现在 `MODULE.M2/M3=True` 会 `NotImplementedError`，防止抢跑

## 6. 不要做

不要与 B8 抢同一份 4 卡。不要 SceneFlow-only。不要开两个模块。不要在没过 V2 时 KITTI 提榜。不要 scancel 264842 / 264843。
