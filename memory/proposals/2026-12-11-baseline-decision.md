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

**基线 = B8**：八集（sceneflow / tartanair / crestereo / sintelstereo / vkitti2 / instereo2k / fallingthings / carlahighres），40k 步，LR 1e-4，batch 16，480×640，`mixlap_40`，`GRADIENT_LOSS_WEIGHT=0`，DAv2-S + LoRA(r8/α16)，41 箱线性，`MAX_DISP=800`。

**同时修订指标层级**：ETH3D 不再作为主判据（理由见第 2 节，本地实测），主判据改为 **Middlebury + KITTI 细分阈值 + WMG 稠密 GT 三组并用**。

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

## 5. 立刻要做的零成本测量（不训练）

对 4 个已有权重跑同一套评估，建立基线数字——**新的主判据下我们一个数都没有**：

| 权重 | 状态 | 用途 |
|---|---|---|
| `ckpts/official/SynLarge/DAv2S-4.pth` | 本地有 | 参考上界 |
| `ckpts/SynLarge/DAv2S-4-gma-v11/42/step_040000.pth` | 本地有 | 历史对照 |
| v12 | 集群 | 历史对照（六集） |
| R1 / R2（若可分辨为无模块对照） | 集群 | 八集参考，可能直接当基线 |

评估内容（全部本地可跑或集群推理）：
- KITTI 12/15 训练划分：D1、bad@1、bad@2、EPE（bg/fg/all）
- Middlebury F/H/Q：BP-2、BP-4、RMSE
- ETH3D 27 景：BP-0.5/1/2（作鲁棒性行）
- WMG 留出 4 景：边界带 bad@1/3、平坦区 bad@3、候选选对率
- **MDE**：同权重换 resize / 分块，重复 3 次取 2σ

产出：一张"基线数字表"。**在这张表出现之前，任何模块实验都不该开始**——否则又是拿没有刻度的尺子量。

---

## 6. 待确认

| # | 问题 | 影响 |
|---|---|---|
| 1 | R1、R2 的 config 与结果（是否八集无模块？grad 权重是多少？） | 若是，直接复用为基线，省 6 h；且可用它量化"grad 0.5 vs 0"的代价 |
| 2 | 集群上是否保留 v12 的 1/2/3 万步 checkpoint | 用于"早停是否更好"的旁证（不占训练） |
| 3 | Middlebury 的 F/H/Q 是否含 GT（MiddEval3 training 有 GT，test 需提交） | 决定主 C 的快迭代能否用 GT，还是只能靠提交 |