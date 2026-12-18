---
title: 可替换基线评估：PromptStereo（CVPR 2026）为首选
type: decision-proposal
updated: 2026-12-18
status: pending-review
author: designer
audience: agent
inputs: Windsrain/PromptStereo 仓库与训练配置（2026-12-18 查）、WAFT 2603.24836、2026-12-11 调研
---

> **约束更新（2026-12-18）**：PromptStereo 用 DAv2-**ViT-L** 骨干，**本环境训不了（ViT-L 无法运行训练）**。据此重排：
> - **PromptStereo 不再作 host**。只保留"推理做标尺"的可能：它的 backbone 是冻结的（`model/promptstereo/extractor.py` 里 `freeze_module(self.pretrained)`），如果只做推理能跑，就继续做标尺；不能跑就完全弃用。
> - 刚查了 GREATEN-Stereo 的官方训练脚本：`--backbone_type vitl --backbone_ckpt depth_anything_v2_vitl.pth`，**同样要 ViT-L**，也不能当 host。
> - "2026 + 最强一档 + 我们能训"三条同时满足的候选已不存在。剩下可训的是 **DEFOM-Stereo ViT-S（CVPR 2025，18.5M，论文在 RTX 4090 上训练，SceneFlow-only 200k）** 和 LiteMatch（2026，3.36–9.58M，但 SceneFlow 1M iter、A6000 4–5 天，贵）。
> - **结论改为：留在 WAFT**（ECCV 2026，DAv2-S 训得动，B8/M1/M2 都在上面）。对外可比性走榜单提交，不再靠换 host 解决。
> - **源码核查（2026-12-18）**：PromptStereo 只带一份 `config/model/promptstereo.yaml`（encoder: vitl, features 256, out_channels [256,512,1024,1024]）；HF 四个权重也全是 ViT-L。但仓库内 `model/depth_anything_v2/dpt.py:191-196` 的 `intermediate_layer_idx` 支持 vits/vitb，且 `model/promptstereo/*.py` 里没有写死 256/1024 之类通道数（全部读 `cfg.pretrained_model.features/out_channels`）——改成 `encoder=vits, features=64, out_channels=[48,96,192,384], checkpoint=depth_anything_v2_vits.pth` 可以搭出一个 PromptStereo-S 版本。**但没有官方的 ViT-S 权重**，得从零训，数字不能与论文表并列；且能否在 4×A100 训得动要实测。


# 可替换基线评估

## 0. 结论

**如果一定要换到一个"协议可执行、数字能上论文表"的基线，首选 PromptStereo（CVPR 2026）。**

能换的只有它；其余 2026 模型要么要百万级数据，要么没公开权重，要么比 2025 还旧。

但**不必急着换**。先用一件零训练的事定夺：拿 PromptStereo 公开的权重，在我们 KITTI-15 training All 口径上跑一遍，和 B8（3.1863 / bad@3 3.436）放在一起看差多少。差得大就换，差得不大就留在 WAFT 上，靠榜单做对外证明。

---

## 1. 与 WAFT 的差别

| 项 | WAFT-Stereo（现在的 host） | PromptStereo |
|---|---|---|
| 出处 | ECCV 2026 | CVPR 2026 |
| 公开代码 | ✓ | ✓ `Windsrain/PromptStereo`，训练代码 2026-05-14 更新 |
| 公开权重 | ✓（HuggingFace，SynLarge） | ✓ 四个：SceneFlow-192 / SceneFlow-576 / Unlimited-192 / Unlimited-576 |
| 训练数据 | 12 个合成集，约 330 万对（我们缺一半） | **`train_sceneflow.yaml` 就是 SceneFlow-only**，35k 对，我们盘上有 |
| 辅助数据 | — | `train_unlimited.yaml` 另用 FSD、TartanAir、CREStereo、FallingThings，从 sceneflow_192 热启动 |
| 迭代器 | ViT-S（patch=8），3 次 delta | 单目深度解码器（PRU）+ 单目 encoder（DAv2-L） |
| 迭代次数 | 3 | train 16 / valid 32 |
| 输入 | 480×640 | 384×768 |
| 最大视差 | MAX_DISP 800（消融 320） | 192 或 576 |
| 上一版公开数字 | — | SceneFlow-only：KITTI-15 Bad3.0 all 4.59、ETH3D Bad1.0 1.56、Mid-T Bad2.0 6.03；Unlimited：3.40 / 0.97 / 5.97 |

**要点**：PromptStereo 的 canonical 协议是 SceneFlow-only，我们的盘上有 SceneFlow、代码和权重已公开，所以能完整复现并直接和它的论文表并排。WAFT 的 SynLarge 复现不出来。
它的架构依赖 DAv2-L（viT-L 权重 1.34GB 可下载）。

---

## 2. 其他候选为什么不合格

| 候选 | 结论 |
|---|---|
| DEFOM-Stereo (CVPR 2025) | SceneFlow 200k 可跑，但 2025 年的，比 2026 旧；可做备份，不作首选 |
| GREATEN (2026) | 代码有（`JarvisLee0423/GREATEN-Stereo`），SceneFlow 从零训练；需要法向先验；权重未确认公开 |
| WAVE-Stereo (2026) | 9 个合成集，我们只有 5（缺 FSD、IRS、SynClearDepth、UnrealStereo4K） |
| LiteMatch (2026) | 代码有（`CVPR-Lab-TCD/LiteMatch`），SceneFlow 1M 迭代；偏轻量，不是最强一档 |
| FoundationStereo / MonSter++ / LAS2 / Fast-FS | 要百万级数据或伪标签，复现不了 |
| SGT / ARStereo（12 月新） | 太新，结果未核；ARStereo 还依赖自建 ARS 数据 |

---

## 3. 两个不能立刻换的理由

1. **换 host = 前面的工作全部搁置**。B8、M1、M2（在训）都是针对 WAFT 的插入点（delta_proj / disp_up / 箱中心）。换到 PromptStereo 要重找插入点、重做 B 基线（SceneFlow-only 训练 + 参考数）。
2. **PromptStereo 的绝对指标并不比 WAFT 好**（SceneFlow-only 的 Bad3 4.59，比 WAFT 在 SynLarge 下差；但那是两种协议，不可比）。换过去解决的是"可比"，不是"更强"。

---

## 4. 建议的三步

| 步 | 做什么 | 成本 | 结果 |
|---|---|---|---|
| **1** | **标尺**：下 PromptStereo 的 SceneFlow-192 与 Unlimited-192 权重，用 KITTI-15 training All 同一评估跑一次（也跑 B8） | 小时级，零训练 | 同口径下 B8 与 2026 公开模型的差距 |
| **2** | **把 B8 交榜单**：B8 → KITTI 3k 微调 → KITTI 2015 test；B8 → ETH3D test 零样本 | 3k 步 + 提交 | 一个公开的绝对数字，对外可比 |
| **3** | 若第 1 步显示 B8 落后很多（如 D1 差 >1 点），换 PromptStereo 做 host；否则留 WAFT，等过 V2 的模块提榜 | — | 决定 |

**第 1 步是这一步的关键**：它几乎免费，并且能直接回答"我们当前这套 8 集 40k 的方案，和 CVPR 2026 的公开模型差多少"。

---

## 5. 一点事实校准

我们的 `bad@3` 是 3.436（B8）；PromptStereo SceneFlow-only 的 `Bad3.0` 是 4.59、Unlimited 是 3.40。两者口径不完全相同（MAX_DISP、训练数据不同），只能当量级参考：**我们的 8 集 40k 大约在它 Unlimited 档附近，远好于 SceneFlow-only 档**。这支持"我们的训练配方不算弱"，但需要第 1 步做同口径验证。
