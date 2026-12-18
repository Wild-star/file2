---
title: 标尺实验与换基线判定 —— 详细执行计划
type: plan-proposal
updated: 2026-12-18
status: pending-review
author: designer
audience: agent, remote-operator
depends_on: proposals/2026-12-18-unified-protocol.md、proposals/2026-12-18-baseline-alternatives.md
---

> **约束更新（2026-12-18）**：本环境无法训练 ViT-L 模型（PromptStereo 用 DAv2-ViT-L；GREATEN 的训练脚本也是 `--backbone_type vitl`）。
> - **本计划的 R1–R4 只保留"推理"用途**（标尺实验不需要训练）。若 PromptStereo 的权重连推理也跑不动（显存），就放弃这整个标尺，直接用论文表数字作背景（注明不可同口径比）。
> - **§4 的判定"换 host"一条作废**：PromptStereo 不能训，换过去也无从做模块。判定只剩两种：留在 WAFT（把 B8 提榜）或"无可用替代"。
> - 先试：PromptStereo 的 backbone 是冻结的（`model/promptstereo/extractor.py` 的 `freeze_module`），显存大头在激活；若 OOM，可 batch=1、crop 384×768 试。若仍不行，按上条放弃。
> - §6 的"迁移到 PromptStereo"整节不再执行。


# 标尺实验与换基线判定

## 0. 目的、产出、约束

**目的**：用 PromptStereo 的公开权重当外部标尺，回答一个问题——继续留在 WAFT，还是把 host 换到 PromptStereo。

**产出**：一张"同集同指标"的对照表（4–5 个模型 × 2 个数据集）+ 一条判定（留 / 换）。

**约束**
- 全部只做推理，**不训练**。
- 不打断正在跑的 M2（占卡 264843）。推理排在 M2 结束后，或用空闲卡；不 scancel、不抢卡。
- 不改 M2 代码与配置。
- 不许把 PromptStereo 的数字与我们的数字跨口径比；必须由同一套评估脚本算。

**预计**：0.5–1.5 天（含环境搭建）。

---

## 1. 前置清单（Day 0，约 2 h）

| # | 项 | 具体 | 验收 |
|---|---|---|---|
| 1 | 代码 | `git clone https://github.com/Windsrain/PromptStereo`，记录 commit hash | 能 import；`evaluate_stereo.py` 存在 |
| 2 | 权重（必下） | HuggingFace `Windsrain/PromptStereo`：`sceneflow_192.safetensors`、`unlimited_192.safetensors` | 能加载，记录文件大小/sha256 前 12 位 |
| 3 | 权重（可选） | `sceneflow_576.safetensors`、`unlimited_576.safetensors` | 同上 |
| 4 | 骨干 | `depth_anything_v2_vitl.pth`（1.34 GB，HF depth-anything/Depth-Anything-V2-Large），放到 repo 期望的 `checkpoint/depth_anything_v2_vitl.pth` | 文件存在 |
| 5 | 环境 | 新 conda（README 写 py3.12）：`pip install tqdm numpy wandb opt_einsum hydra-core imageio scipy torch torchvision opencv-python matplotlib xformers accelerate scikit-image` | `accelerate launch evaluate_stereo.py --help` 可跑 |
| 6 | 数据路径 | 它的配置里写死 `/data/datasets/kitti`、`/data/datasets/eth3d`、`/data/datasets/sceneflow`；用 symlink 指到盘上现有路径 | dataloader 能取到 1 个 batch |
| 7 | 显存 | PromptStereo 用 DAv2-L（ViT-L），比 DAv2-S 重，先在 1 张 A100 上试 `evaluate_stereo.py` 的 KITTI 2015 训练集 | 能跑单 batch |

**注意**：仓库的 `config/evaluate_stereo.yaml` 里数据根目录是 `/data/datasets/...`，改自己的路径时不要改仓库文件（用 config 覆盖或软链）。

---

## 2. 必须自己写的评估桥（关键，不要用它的汇总）

**原因**：`evaluate_stereo.py` 的算法与我们的统一口径不一致——

- 它的 `Bad τ` 是**逐图求比例再平均**，我们的是**像素加权**；
- 它会用 `valid & (disp_gt < cfg.max_disp)` 做掩码（等于 `GT<192` 掩码），我们的协议**禁止**这个掩码；
- 它不报 D1（>3px 且 >5%）。

**写一个独立脚本** `scripts/eval_ref_models.py`（新文件，只读旧代码，不改 PromptStereo repo）：

| 参数 | 说明 |
|---|---|
| `--model {waft,promptstereo}` | 两种前向 |
| `--ckpt PATH` | 权重 |
| `--max-disp N` | 模型自己的最大视差（WAFT-B8=320；PS-192=192；PS-576=576） |
| `--dataset {kitti2015_train,eth3d_train}` | 数据集 |
| `--out runs/eval/ruler_<tag>.json` | 输出 |

- **PromptStereo 路径**：按它的 `evaluate_stereo.py` 的前向写法——`InputPadder(divis_by=32)`、`model(left, right, valid_iters=32, test_mode=True)`、`padder.unpad`。
- **WAFT 路径**：复用 `bridgedepth.utils.eval_disp` 的模型调用，但指标用本脚本自己的像素加权计算，不复用其 bad 聚合。
- **统一指标**（全部在 unpadded 原图尺寸上算，`valid = valid_gt >= 0.5`，**不额外加 GT 阈值掩码**）：
  - `D1 = ((err>3) & (err/gt>0.05)).sum() / n_valid`
  - `bad1/2/3`、`EPE = err.mean()`
  - 报 `n_valid`
- **回退守卫**：WAFT-B8 跑本脚本，必须复现 KITTI-15 `n_valid=18,375,136`、`D1=3.1863`（与 `memory/experiments.md` 对齐）。对不上先查脚本，不要往下比。

---

## 3. 实验矩阵

| Tag | 模型 | 权重 | MAX_DISP | 数据集 |
|---|---|---|---|---|
| **R0** | WAFT **B8**（我方对照） | `ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth` | 320 | KITTI-15 training All；ETH3D training 27 景 |
| **R1** | PromptStereo SceneFlow-192 | `sceneflow_192.safetensors` | 192 | 同上 |
| **R2** | PromptStereo Unlimited-192 | `unlimited_192.safetensors` | 192 | 同上 |
| **R3** | PromptStereo Unlimited-576 | `unlimited_576.safetensors` | 576 | 同上 |
| **R4**（可选） | PromptStereo SceneFlow-576 | `sceneflow_576.safetensors` | 576 | 同上 |

- R0 同时用来校验桥是否正确。
- R1 是它的 canonical SceneFlow-only（与它论文的 "SceneFlow" 块对应）；
- R2/R3 是它的 Unlimited 档（对应论文的 "Unlimited" 块）。
- 两个数据集各产一行（KITTI-15 All D1 主，ETH3D BP-1 副）。

**为什么需要 192 与 576 两档**：PromptStereo 的默认 `gwc_max_disp=192`，而 KITTI 的视差可以到 ~200+；它们的 576 版本是对大视差评测的那一档（README 专门给了命令）。只比 192 会委屈它。

---

## 4. 判定规则（提前写死，避免事后挑指标）

记 $D1_{B8}=3.1863$，$D1_{PS}=\min(\text{R1}\sim\text{R3 的 D1})$，$\text{MDE}=0.155$，$2\times\text{MDE}=0.31$。

| 情况 | 判定 | 下一步 |
|---|---|---|
| $D1_{B8}-D1_{PS}\ge 0.31$ | **PromptStereo 明显强 → 换 host** | 走 §6 |
| $|D1_{B8}-D1_{PS}|<0.31$ | **同档 → 留 WAFT** | 走 §5（把 B8 提榜） |
| $D1_{B8}$ 比 $D1_{PS}$ 好 $\ge0.31$ | 留；并且说明 8 集 40k 的配方不弱 | 走 §5 |
| 介于 0.31–0.50 | 边缘：看 bad@2 与 ETH3D BP-1 三项投票，至少两项同向才换 | — |

**不硬凑**：若表里 B8 落后但差距主要在 576/Unlimited 档（更强的数据训练），也记"换"；因为可比性是目的，不是实力评判。

---

## 5. 若"留"：下一步（B8 提榜，uplink）

不换 host 的情况下，唯一能把数字接到公共坐标系的办法是榜单。

| 步 | 内容 | 命令/要点 |
|---|---|---|
| 5.1 | B8 的 KITTI 3k 微调 | 372×1240、batch 16、LR 1e-4、3k 步、`MAX_DISP=320`；从 B8 权重起；产出 `ckpts/.../b8-kitti3k/step_003000.pth` |
| 5.2 | KITTI 2015 test 预测 | 用 WAFT 仓 `submission.py`（它已有 `create_kitti_submission`）；MAX_DISP 按训练设 320 |
| 5.3 | ETH3D test 零样本 | 不用微调；用 B8 权重直接生成提交文件 |
| 5.4 | 提交 | KITTI / ETH3D 官网账号（需拿到）；记录提交日期、权重 hash、返回的全部指标 |
| 5.5 | 写回 | 把榜上的数字写进 `memory/experiments.md` 新增一栏 "公开榜单" |

这一条与 `MASTER-PLAN` 的 S7 一致（S7 原本只对"过 V2 的模块"开放；这里对 B8 基线开一次，目的是给整套口径一个绝对锚点，不是给模块提榜）。

---

## 6. 若"换"：迁移到 PromptStereo 的步骤

1. **冻结现状**：WAFT 线（B8、M1 失败、M2 进行中）全部记历史，不再引用其数字作对外结论；M2 的 10k 检查若不花钱也可以跑完，但结果只内部用。
2. **基线取它的公开权重**：直接用 `sceneflow_192`（canonical SceneFlow-only）和 `unlimited_192`，论文表里的数字（KITTI-15 Bad3.0 4.59 / 3.40，ETH3D 1.56 / 0.97，Middlebury 6.03 / 5.97，EPE）作为对照行。
3. **确认训练环境能跑**：按其 `config/train_sceneflow.yaml`（crop 384×768、`train_iters=16`、`valid_iters=32`、bf16、SceneFlow only、`gwc_max_disp=192`）试 1 个 epoch/少量步；记录实际 max_steps（scheduler 配置）与显存。
4. **模块重做插入点**：M1 序关系融合（进中段特征）/ M2 离散选择（在其 `disp_pred` 后）/ M3 不再移植（它是 WAFT 的 41 箱特有）。要看 `model/promptstereo.py` 的实际结构后才能定。
5. **模块判定口径**：以它的 SceneFlow-only 表为参照（同表可比），判据仍是 ≥2×MDE。

**代价先说清**：换过去意味着 WAFT 全部历史作废、插入点重找、要从公开权重重新起；而 PromptStereo 的绝对精度未必高于 WAFT（SceneFlow-only 的 Bad3 4.59 是比 WAFT 的 SynLarge 协议弱的一档，但那不是同协议，不能比）。换它解决的是**可比性**，不是**更强**。

---

## 7. 排期

| 时间 | 事项 |
|---|---|
| Day 0（2 h） | §1 前置：clone、下载权重与 DAv2-L、环境、数据软链 |
| Day 1 上午 | 写 `scripts/eval_ref_models.py`；跑 R0 复现门（KITTI-15 的 D1=3.1863，n_valid=18,375,136） |
| Day 1 下午 | R1、R2（192）；R3/R4（576）若显存够 |
| Day 1 收尾 | 汇总表 → 判定（留/换）→ 写进 `memory/experiments.md` 的"标尺"一节 |
| Day 2 | 按判定进入 §5 或 §6 |

**排程注意**：等 M2 的 10k 判读（V0-3/V1）出来之前不要占用整张 4-GPU；推理只占 1 卡或等空闲。若 M2 10k 结果先出，先看 M2。

---

## 8. 验收（每步的勾）

- [ ] PromptStereo repo 的 commit hash 记录在案
- [ ] 四个权重 sha256 前 12 位记录在案（`runs/eval/ruler_meta.json`）
- [ ] R0 复现了 `n_valid=18,375,136`、`D1=3.1863`
- [ ] 每个 tag 输出 `runs/eval/ruler_<tag>.json`，含 `n_valid`
- [ ] KITTI-15 与 ETH3D 两个数据集都跑了
- [ ] 没有用 `GT<192` 掩码（脚本显式打印所用 mask 规则）
- [ ] 判定表按 §4 的数字给，不夹带主观描述

---

## 9. 风险与处理

| 风险 | 处理 |
|---|---|
| 显存不足（DAv2-L） | 单卡 batch 1，`valid_iters` 试 32；若爆，看它的 config 是否可 env 覆盖批大小 |
| PromptStereo repo 的 dataset root / 变量名与我们不同 | 用 symlink 或改必拷贝 config，不改 repo |
| 它的 `evaluate_stereo.py` 的 `max_disp` 掩码会过滤像素 | 桥脚本按统一协议显式 `valid=valid>=0.5`，不叠阈值 |
| KITTI 2015 的 `disp_gt < max_disp` 导致 n_valid 对不上 | 只用于交叉校验：我们的 n_valid 必须与 `experiments.md` 18,375,136 相同 |
| 下载慢或 API 限流 | 权重在 HF 一直可以下；用 `huggingface-cli download` 或 curl |
| 占卡冲突 | 等 M2 结束；或只跑 1 卡推理（若 host 作业空闲） |

---

## 10. 一句话

**先不换。用 PromptStereo 公开的四个权重，在我们的 KITTI-15 training All 与 ETH3D 27 景上跑一遍；它跑得比 B8 好 0.31 个 D1 点以上就换 host，否则留 WAFT 把 B8 提榜。这个实验全是推理，预计一天内出结果。**
