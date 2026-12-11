---
title: 基线选定与指标层级修订
type: decision
updated: 2026-12-11
status: active
author: designer
audience: agent
inputs: 本地实测（ETH3D 5 景逐迭代精度、41 箱覆盖度）、memory/decisions.md、memory/experiments.md
---

# 基线选定与指标层级修订

## 0. 结论

**基线 = B8（base 为 WAFT-Stereo，ECCV 2026）**：八集（sceneflow / tartanair / crestereo / sintelstereo / vkitti2 / instereo2k / fallingthings / carlahighres），40k 步，LR 1e-4，batch 16，480×640，`mixlap_40`，`GRADIENT_LOSS_WEIGHT=0`，DAv2-S + LoRA(r8/α16)，41 箱线性，`MAX_DISP=800`。

**同时修订指标层级**：ETH3D 不再作为主判据（理由见第 2 节，本地实测），主判据改为 **Middlebury + KITTI 细分阈值 + WMG 稠密 GT 三组并用**。

> **执行约束（2026-12-11 更正）**：所有训练与评估都在**远程服务器**上做，本机无法访问 KITTI / Middlebury / 集群权重。本机只能跑本地那两份副本（ETH3D 27 景、WMG 30 景）。因此本文档的定位是**可远程执行的规范**，不是"我来跑"。第 5 节与第 7 节给出的命令、输出格式、验收口径，目的是让远程执行方**不必回问**即可完成。

---

## 1. 基线为什么选 B8

### 1.1 三条选择标准

| 标准 | 说明 |
|---|---|
| **可复现可修改** | 我们必须在它的基础上加模块并重训。官方权重是 12 集 / 400k 步配方，我们拿不到那些数据集，**无法当基线**，只能当参考行 |
| **数据在盘** | 八集全部在盘；十二集里的 `fsd`/`unrealstereo4k`/`wmgstereo`/`spring`/`tartanground` 不在可用清单 |
| **接近学术区间** | 八集比六集覆盖更广，基线更可信；v12（六集）只作历史对照 |

### 1.2 候选对照

| 候选 | 数据 | 步数 | grad 权重 | 已知结果 | 能否当基线 |
|---|---|---|---|---|---|
| 官方 `DAv2S-4.pth` | 12 集 SynLarge | 400k | 未知 | KITTI-15 D1 3.20 / bad@3 3.46 | **否**（配方不可复现），仅参考行 |
| **v12** | 6 集 | 40k | 0.5（默认，未显式设置） | D1 3.34 / bad@3 3.60 | 否（六集，覆盖不足），历史对照 |
| **R1 / R2** | 8 集 | 未知 | 未知 | **未知** | **待确认配置**：若为"八集无模块"可直接复用 |
| **B8（新建）** | 8 集 | 40k | **0** | 待测 | **是** |

### 1.3 为什么 grad 权重定为 0

`GRADIENT_LOSS_WEIGHT` 在 `default.py` 里默认 0.5，而**所有 configs 都没有显式设置**，等于 v11/v12/v14 一直在用一个没人选择的默认项。`gradient_loss`（`loss.py:48-72`）对误差的空间梯度做无差别 L1，**在深度不连续处压制误差梯度**——而 M1/M2 的靶子正是边界带。

设为 0 是**修正一个误配置**，不是新增变量。代价：与旧 v12/R1/R2 不可比，所以旧结果全部降为历史行，模块判定只在 B8 内部进行（单变量成立）。

### 1.4 YAML 规格（可直接落地）

```yaml
# configs/SynLarge/DAv2S-4-b8.yaml
# B8 基线：八集 + grad=0。模块对比的唯一对照。
ALGORITHM: "waft"
WAFT:
  MAX_DISP: 800
  LOSS: ['mixlap_40']
  BIN_SPACING: "linear"
  GMA: False
  GRADIENT_LOSS_WEIGHT: 0.0        # 修正默认 0.5 的无差别误差梯度压制
  FEATURE_ENCODER:
    TYPE: "dav2"
    ARCH: "vits"
    LORA_RANK: 8
    LORA_ALPHA: 16
  ITERATIVE_MODULE:
    TASK: ['delta', 'delta', 'delta']
    DELTA_ITER: {TYPE: "vit", ARCH: "vits", PATCH_SIZE: 8}
    PROP_ITER:  {TYPE: "vit", ARCH: "vits", PATCH_SIZE: 8}
DATASETS:
  TRAIN: ("sceneflow", "tartanair", "crestereo", "sintelstereo",
          "vkitti2", "instereo2k", "fallingthings", "carlahighres")
  MUL: (1, 1, 1, 1, 1, 1, 1, 1)
  CROP_SIZE: [480, 640]
  TEST: ("things",)
TEST:
  EVAL_PERIOD: 10000
  EVAL_AT_START: False
  EVAL_THRESH: (['0.5', '1.0', '3.0'],)
  EVAL_MAX_DISP: [null]
  EVAL_ONLY_VALID: (True,)
SOLVER:
  MIX_PRECISION: True
  NO_RESUME_OPTIMIZER: True
  IMS_PER_BATCH: 16
  MAX_ITER: 40000
  CHECKPOINT_PERIOD: 10000
  BASE_LR: 0.0001
  RESUME: "ckpts/official/SynLarge/DAv2S-4.pth"
```

与 v12 的唯一差异：`TRAIN` 加两集、`MUL` 补两项、`GRADIENT_LOSS_WEIGHT: 0`、`EVAL_THRESH` 增加 0.5 与 1.0 两档（为了在训练中就看见细阈值）。

**消融用变体（`configs/SynLarge/DAv2S-4-b8-abl.yaml`）**：仅把 `MAX_DISP` 从 800 改为 **320**。依据：WAFT 论文自身的消融即 `Dmax=320`，且其消融评估集为 ETH3D + Middlebury train split。320 下 41 箱在 1× 的间距为 8 px，ETH3D（视差 1.2–35.5）覆盖约 4–5 个箱中心，消除 800 下的"仅 1 个箱中心"畸变。**终版提交时回 800。**

---

## 2. 本地实测：ETH3D 不能作主判据

### 2.1 41 个箱在各数据集上的覆盖

`waft.py:231` 的箱中心在 1× 单位下间距 **20 px**：

| 数据集 | 视差范围（1×，实测） | 落范围内容的箱数 | 箱中心 |
|---|---|---|---|
| **ETH3D** | 1.2 – 35.5 | **1** | [20] |
| WMGStereo | 57.1 – 209.4 | 8 | [60, 80, …, 160] |
| KITTI | 0 – 230 | 12 | [0, 20, …, 100] |

**ETH3D 的初始分类几乎无用**——这也解释了 WAFT 为何用 `MAX_DISP=800`：那不是为了 ETH3D，是为了 Middlebury（全分辨率视差可达数百）。

### 2.2 实测：ETH3D 上迭代 1 就收敛，迭代 2/3 接近噪声

官方权重，ETH3D 5 景，中心裁剪 288×512：

| 场景 | init EPE | iter1 | iter2 | iter3 | bad@0.5（iter3） |
|---|---|---|---|---|---|
| delivery_area_1l | 4.701 | 0.085 | 0.071 | **0.067** | 0.48% |
| electro_1l | 6.728 | 0.145 | 0.137 | **0.132** | 1.35% |
| playground_1l | 5.666 | 0.211 | 0.216 | **0.219 ↑** | 3.27% |
| terrains_1l | 5.628 | 0.214 | 0.172 | **0.160** | 2.35% |
| facade_1s | 2.823 | 0.080 | 0.093 | **0.095 ↑** | 0.13% |

三条推论：

1. **初始分类在 ETH3D 上贡献为负**（EPE 2.8–6.7，bad@1 95–99.9%），全靠 iter1 的回归拉回来。
2. **iter1 之后已饱和**：iter2/3 的改善在 0.002–0.05 px 量级，**5 景里有 2 景变差**（playground 0.211→0.219、facade 0.080→0.095）。
3. 因此 ETH3D 基本在测"**能否从粗初始化一步拉回**"，而不是"迭代细化的质量"。用它判定 M2/M4 这类后期细化模块，**几乎没有可动空间**；用它判定"改善初始化"的改动，又会变成"补偿我们自己的箱配置"——审稿人会直接指出这一点。

**副作用（有价值）**：这也否掉了我此前"迭代不足"的猜测——至少在 ETH3D 上迭代 1 次就到顶了。

---

## 3. 修订后的指标层级

| 层级 | 指标 | 为什么 |
|---|---|---|
| **主 A（内部机制）** | WMGStereo 留出 4 景（稠密 GT，8 箱）：**边界带 bad@1/bad@3、平坦区 bad@3、EPE、候选选对率** | 唯一能算边界带的地方；8 箱意味着初始化有意义；稠密 GT 让中间量可算 |
| **主 B（驱动场景）** | KITTI 2012/2015 训练划分（12 箱）：**D1**（可比性）+ **bad@1、bad@2、EPE**（敏感性） | 12 箱初始化有效；3 px 的 D1 太钝，加细阈值才能看见模块效应 |
| **主 C（对外可比）** | Middlebury **F/H/Q**：**BP-2、BP-4、RMSE** | 800 箱正是为它设的，初始化有效；三档分辨率直接反映"1/2 分辨率 + 上采样"的效应 |
| 辅（鲁棒性探针） | ETH3D 27 景：BP-1 / BP-2 | **只报告，不判定**。它衡量"从粗初始化恢复"的能力，是一个独立的鲁棒性维度 |
| 对外锚点 | Middlebury 榜单、KITTI testing 榜单、ETH3D testing 榜单 | 同榜可比；但**主锚点应是 Middlebury 与 KITTI**，ETH3D 榜单数字需注明箱配置 |

**判定规则（写死）**：一个模块算"有效"，须满足
- **主 A** 的边界带 bad@3 或 bad@1 改善 ≥2×MDE，**且**
- **主 B 或主 C 至少一个**同向改善 ≥2×MDE，**且**
- 其余指标劣化不超过 MDE。

只看 ETH3D 数字不得结案。

---

## 4. 基线不变量（锁定，防止后续漂移）

以下项在全部模块实验中**不许改**，改了就不是同一个基线：

```
数据：八集及其顺序、MUL 全 1
步数 40000 / LR 1e-4 / OneCycle / batch 16 / crop 480×640
损失 mixlap_40；GRADIENT_LOSS_WEIGHT = 0
MAX_DISP 800；41 箱；linear
骨干 DAv2-S + LoRA r=8 α=16（冻结骨干，只训 LoRA）
迭代 TASK = 3 × delta；DELTA_ITER/PROP_ITER 均为 vits patch8
精度 bf16；GRAD_CLIP 1.0
```

**允许变的只有模块本身**，以及为模块必需的辅助损失（须在报告中单列权重）。

---

## 5. 远程执行单（零训练，先出基线数字表）

### 5.1 为什么必须先做

新的主判据（WMG 边界带 / KITTI 细阈值 / Middlebury）下，**我们一个基线数字都没有**。`memory/experiments.md` 里只有 KITTI D1/bad@3 两列。在这张表出现前，任何模块实验都是在没有刻度的尺子上量。

### 5.2 E1 基线数字表

**输入（4–5 个权重）**

| tag | 路径（集群） | 备注 |
|---|---|---|
| `official` | `ckpts/official/SynLarge/DAv2S-4.pth` | 参考上界（12 集 / 400k） |
| `v11` | `ckpts/SynLarge/DAv2S-4-gma-v11/42/step_040000.pth` | 历史对照 |
| `v12` | `ckpts/SynLarge/DAv2S-4-ctrl-v12/42/step_040000.pth` | 历史对照（六集） |
| `r1` / `r2` | 由执行方补 | **若为八集无模块，可能直接作基线** |

**评估集与区域**

| 数据集 | 划分 | 区域 | 指标 |
|---|---|---|---|
| KITTI 2015 | training（200 对） | bg / fg / all | D1、bad@1、bad@2、bad@3、EPE |
| KITTI 2012 | training（194 对） | noc / all | Out-2、Out-3、EPE |
| Middlebury | MiddEval3 **F / H / Q**（仅含 GT 的划分） | noc / all | BP-2、BP-4、RMSE |
| ETH3D | training 27 景 | noc / all | BP-0.5、BP-1、BP-2、EPE |
| WMGStereo | 留出 4 景（`10057d6a` / `1026e4c4` / `1094a001` / `10b352dc`） | 有效像素 | 边界带 bad@1/bad@3、平坦区 bad@3、EPE、**候选选对率** |

**输出格式（写死，便于横向对齐）**

`runs/eval/<tag>.json`：

```json
{
  "tag": "v12",
  "ckpt": "ckpts/SynLarge/DAv2S-4-ctrl-v12/42/step_040000.pth",
  "config": "configs/SynLarge/DAv2S-4-ctrl-v12.yaml",
  "iters": 3,
  "datasets": {
    "kitti2015_train": {
      "n_valid": 0,
      "all":  {"d1":0.0,"bad1":0.0,"bad2":0.0,"bad3":0.0,"epe":0.0},
      "bg":   {"d1":0.0,"bad1":0.0,"bad2":0.0,"bad3":0.0,"epe":0.0},
      "fg":   {"d1":0.0,"bad1":0.0,"bad2":0.0,"bad3":0.0,"epe":0.0}
    },
    "middlebury_F": {"n_valid":0,"noc":{...},"all":{...}},
    "eth3d_train":  {"n_valid":0,"noc":{...},"all":{...}},
    "wmg_heldout":  {"n_valid":0,"band_bad1":0.0,"band_bad3":0.0,"flat_bad3":0.0,"epe":0.0,"cand_hit_1px":0.0}
  }
}
```

**验收口径（执行方自检，不用回问）**
1. 每个数据集必须报 `n_valid`，缺失即视为未完成。
2. `v12` 的 `kitti2015_train.all.d1` 应落在 **3.34 ± 0.03**（与 `memory/experiments.md` 对齐），否则先查评估口径而不是继续。
3. `official` 的 KITTI-15 all D1 应落在 **3.20 ± 0.03**、bad@3 **3.46 ± 0.03**。
4. 不得使用 `GT < 192` 掩码（如代码中存在，需显式关闭并说明）。

### 5.3 E2 噪声底（MDE）

同一权重 `v12`，三种扰动各重复 1 次，共 3 次评估：
- 输入 resize 0.9 / 1.0 / 1.1（推理时缩放）
- 或分块 `inference(size=...)` 的两种块尺寸

对 KITTI-15 all D1、ETH3D noc BP-1、WMG 边界带 bad@3 三个指标各取 2σ，写入同一 json 的 `"mde": {...}`。

**这是后续所有"改善"的门槛；没有它，结论只能写"未检测到"。**

### 5.4 E3 训练 B8（仅在 E1/E2 完成后）

```bash
# 配置见 §1.4；四卡
python main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-b8.yaml --seed 42
```
- `CHECKPOINT_PERIOD: 10000` 已保留 1/2/3/4 万步，**不要只留终值**。
- 1 万步即回传一次 json（同 E1 格式），用于判 V0-3（门控/启用）与"早停是否更好"。

### 5.5 回传方式

执行方把 `runs/eval/*.json` 的汇总填成下表，追加到 `memory/experiments.md`：

| tag | KITTI15 D1 all | KITTI15 bad@2 all | ETH3D BP-1 noc | Midd-H BP-2 noc | WMG band bad@3 | WMG flat bad@3 | cand_hit_1px | 备注 |
|---|---|---|---|---|---|---|---|---|
| official | | | | | | | | 参考上界 |
| v12 | | | | | | | | 历史对照 |
| r1 / r2 | | | | | | | | 待确认 |
| B8 | | | | | | | | **新基线** |

### 5.6 本机已跑过的、需要远程复核的项

以下是我在本机那两份副本上测的，**结论方向可信，但数值需在集群用完整数据复核**：

| 项 | 本机结论 | 复核要点 |
|---|---|---|
| 41 箱覆盖 | ETH3D 仅落 1 个箱中心（间距 20 px） | 与数据无关，纯 config 计算，无需复核 |
| ETH3D 逐迭代 | init bad@1 95–99.9%，iter1 后饱和，5 景中 2 景 iter3 变差 | 用完整 27 景 + 全分辨率复核 |
| 边界带占比 | 2.0–2.6% 像素占 45–54% bad@3 | 用集群完整 WMG 复核；本机只有 30 景 / 595 帧 |
| 候选选对率 61.4% | 仅 4 景中心裁剪 | 用留出 4 景全图复核 |

## 6. 待确认

| # | 问题 | 影响 |
|---|---|---|
| 1 | R1、R2 的 config 与结果（是否八集无模块？grad 权重是多少？） | 若是，直接复用为基线，省 6 h；且可用它量化"grad 0.5 vs 0"的代价 |
| 2 | 集群上是否保留 v12 的 1/2/3 万步 checkpoint | 用于"早停是否更好"的旁证（不占训练） |
| 3 | Middlebury 的 F/H/Q 是否含 GT（MiddEval3 training 有 GT，test 需提交） | 决定主 C 的快迭代能否用 GT，还是只能靠提交 |