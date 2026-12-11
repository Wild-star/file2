---
title: 已测数字
type: experiments
updated: 2026-11-27
status: active
audience: agent
---

> **⚠ 本文件已被 `MASTER-PLAN.md` 取代为主线的权威来源。** 下列内容保留为历史记录与论证细节；凡与总纲冲突，以总纲为准。

# 已测数字

单位是百分数，越低越好。Things 是 FlyingThings 平均误差。KITTI 是 2015 训练划分，官方也是在这套图上零样本测的。

| 模型 | Things 平均误差 | KITTI 平均误差 | KITTI D1 | KITTI 3 像素离群 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 官方、不微调 | 1.023 | 0.910 | 3.20 | 3.46 | 论文零样本 |
| v12 零改动 4 万步 | 0.913 | 0.912 | 3.34 | 3.60 | 对照，已完成 |
| v11 GMA 4 万步 | 0.956 | 0.914 | 日志不可用 | 3.62 | 结案 |
| v13 无界尺度场 | NaN | NaN | 0（无效） | NaN | 数值溢出，无结论 |
| v14 有界尺度场 | 训练中 | 训练中 | 训练中 | 训练中 | 2026-11-27 15:24 开训 |

v12 曲线：1 万步 KITTI D1 / bad@3 已是 3.32 / 3.58，终值 3.34 / 3.60。没有「再训就会回到官方」的趋势。Things 终值 0.913。

尺子线 KITTI 3 像素离群停在 3.58–3.62。v7 是该线真实域最好的一次，仍差于官方。

v14 短程：200 步损失 3.057171，有限。第 0 步校正最大绝对值是 0。大输入下校正约 208，有限。

来源：`ckpts/SynLarge/DAv2S-4-ctrl-v12/42/log.txt`，`ckpts/SynLarge/DAv2S-4-gma-v11/42/log.txt`，`ckpts/SynLarge/DAv2S-4-scale-v13/42/log.txt`，`logs/waft-v14-smoke.out`。这些日志和权重不在 git 里。
