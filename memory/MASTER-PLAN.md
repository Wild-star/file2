---
title: 总纲 —— 停线、归档、健康主线与执行序列
type: master
updated: 2026-12-11
status: active
author: designer
audience: agent, remote-operator
read_first: true
---

# 总纲

> **给远程执行机的读法**：先做 §1 停线，再做 §2 归档，然后只按 §4 的执行序列走。§5 是每一步的验收口径（自检用，不必回问）。任何与本文冲突的旧文档，以本文为准。

---

## 0.0 当前状态（2026-12-18，按 remote 更新）

| 项 | 结果 |
|---|---|
| S1 | 完成。KITTI-15 train All D1：official 3.1962、v12 3.3432、R1 20k 3.2101、R1 40k 3.3354、R2 10k 3.2697、R2 40k 3.3547（`n_valid=18,375,136`）。门禁通过 |
| S2 | 完成。**MDE（KITTI-15 All D1）= 0.155**（B8 40k 换切片 A 3.1863 / B 3.0769，σ=0.077）。ETH3D 的 2σ=2.629 是换分块打坏小图，不作门禁 |
| S3 | 完成。`B8` 40k：Things 1.148、KITTI-15 D1 **3.1863**、bad@3 3.436。**模块对照改为 B8**（不再用 v12） |
| S4 M1 | 结案 `m1_fail_v2`。10k 最好：KITTI D1 3.126（较 B8 改善 **0.061 < MDE 0.155**）、bad@2 5.939、bad@3 3.369；ETH3D BP-1 1.168（比 B8 差 0.086）。40k 回吐 3.229。不重训 M1 |
| S5 M2 | **训练中**（占卡 264843，继任 270460）。几何边界离散选择，10 类，零初始化头，CE 只在合成稠密 GT 边界带。规格见 `proposals/2026-12-18-module-redesign.md` |
| 缺口 | WMG 留出行仍缺；v12 中间 checkpoint 不在；S2b（训练端方差）未做 |
| 观察 | 10k 好、40k 回吐已三次：R1 20k→40k、R2 10k→40k、M1 10k→40k。S2b 有必要 |

---

## 0. 三十秒速览

| 项 | 结论 |
|---|---|
| **基座** | WAFT-Stereo（ECCV 2026），即现有代码库 |
| **任务性质** | 模块级结构创新（M1 序关系融合 / M2 边界离散选择 / M3 多范围候选） |
| **训练协议** | 两阶段：合成预训练（八集 40k 步）→ 按基准微调（KITTI 3k 步 / Middlebury 50k 步 / ETH3D 零样本） |
| **基线** | `B8` = 八集 + `GRADIENT_LOSS_WEIGHT=0` + 40k 步；消融 `MAX_DISP=320`，提交回 800 |
| **判据** | 改善 ≥ 2×MDE；三档报告（内部消融 / 榜单 / 2026 方法背景行） |
| **停掉** | v14 尺度场及其自动续训、v13、v11、v6–v10、插值/合并、以数据或测量为主线的方案 |
| **成本** | 预训练 6.25 h；每模块 6.25 h + KITTI 微调 0.5 h |

---

## 1. 停线清单（远程，按顺序执行）

> 目的：**停止一切会把算力吸到旧线路上的自动行为**，不是删数据。
> 集群路径以 `scripts/` 里的真实值为准：代码根 `/public/home/tangzili/WAFT-Stereo`，conda 环境 `waft-stereo-xf`。

### 1.1 第一步：切断自动续训（最容易漏、后果最重）

`scripts/run_scale_v14_pipeline.sh` 自带"占卡被收掉就等下一张 a100-hold 起来、从 `checkpoint_latest` 续训"的逻辑。**只要还有任何循环/cron 在调用它，它就会持续抢占 4×A100。**

```bash
# 1) 查是否有定时或循环调用
crontab -l 2>/dev/null | grep -nE "scale-v14|run_scale_v14|a100-hold"
ps -eo pid,etime,cmd | grep -E "run_scale_v14_pipeline|a100-hold" | grep -v grep

# 2) 若有，逐条注释掉 cron；对循环进程先记下 pid 再 kill
#    （不要 kill sbatch 提交的 a100-hold，除非确认它没有在跑主线）
```

**验收**：`crontab -l` 中不再出现 `scale-v14`；`ps` 中无 `run_scale_v14_pipeline` 常驻进程。

### 1.2 第二步：取消排队/运行中的 v14 作业

```bash
squeue -u tangzili -o '%i %j %t %M %R'          # 先看清
scancel 258936                                   # 排队中的 3 天占卡，取消
# 若 257732 仍在跑 v14，一并取消；若已结束则忽略
squeue -u tangzili -o '%i %j %t' | grep -i "a100-hold"
```

**验收**：`squeue` 中不再有属于 v14 的作业；`a100-hold` 要么为空，要么只服务于新主线。

### 1.3 第三步：确认没有残留训练进程

```bash
pgrep -af "main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-scale-v14"
pgrep -af "configs/SynLarge/DAv2S-4-gma-v11|DAv2S-4-scale-v13"
# 有输出则 kill -TERM <pid>，等 30 s，再确认
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

**验收**：无 v14/v13/v11 相关进程；`nvidia-smi` 无未知占用。

### 1.4 停止清单（明确列出，逐条勾）

| # | 线路 | 停的理由 | 处理 |
|---|---|---|---|
| 1 | **v14 有界尺度场** | ①它是"残差"不是"模块"，与本轮任务性质不符；②其核心假设（真实图缺的是全局远近尺度）被 `2505.14414` 逐条否掉（应为逐像素配准 / 序关系，且单向注入会被早期噪声误导） | 停训练与续训；已产出的权重与日志**归档不删**，作为负结果 |
| 2 | **v13 无界尺度场** | `exp(尺度)` 溢出，第 1 万步 NaN，无结论 | 归档；不再重跑 |
| 3 | **v11 GMA** | 已结案：KITTI bad@3 3.62 vs v12 3.60，未超噪声；与 M1–M3 无重叠 | 归档 |
| 4 | **v6–v10 尺子线** | 已结案：真实域三项均未优于官方 | 归档；config 保留作历史 |
| 5 | 权重插值 / 模型合并（E1/E2） | 我上一版提出后自行撤回：v12 在 1 万步已退化，沿直线扫描最优必为"别微调"，是预设答案 | 不执行 |
| 6 | 以"数据实验"或"测量学"为主线的方案 | 与本轮"模块级"任务性质不符；降为模块验证的**条件**，不作主线 | 不执行 |
| 7 | `memory/proposals/appendix/stitch-v1-reference.patch` 里的 M6/M7 | 旧设计（连续残差 + 5×5 窗口 + 单边门控），已被 M2 的"离散选择"取代 | 标注废弃，不实施 |

---

## 2. 归档与目录规范

### 2.1 归档（移动，不删除）

```bash
cd /public/home/tangzili/WAFT-Stereo
mkdir -p archive/closed-lines
# 权重与日志一起归档，避免被后续脚本误用
for d in Dav2S-4-scale-v14 Dav2S-4-scale-v13 Dav2S-4-gma-v11; do
  [ -d ckpts/SynLarge/$d ] && mv ckpts/SynLarge/$d archive/closed-lines/$(date +%Y%m%d)-$d
done
mv logs/waft-v14-*.out logs/waft-v14-*.err archive/closed-lines/ 2>/dev/null || true
```

### 2.2 必须保留

| 保留项 | 位置 | 用途 |
|---|---|---|
| 官方权重 | `ckpts/official/SynLarge/DAv2S-4.pth` | 预训练起点 |
| v12 权重 + 1/2/3 万步 checkpoint | `ckpts/SynLarge/DAv2S-4-ctrl-v12/42/` | 历史对照；早停旁证 |
| 八集数据软链 | `datasets/` | 预训练 |
| 三个真实集 | KITTI / ETH3D / Middlebury | 评估与微调 |

### 2.3 文档状态同步（在本仓库提交）

| 文件 | 需要改成 |
|---|---|
| `memory/plan.md` | 重写为"主线：B8 + M1/M2/M3"，删除 v14 运行段，注明 U0–U2 已并入 M1/M2 的验收 |
| `memory/decisions.md` | ①"v12 只做一次"→ 加 MDE 条件；②"主线假设：要补的是远近尺度"→ 降级为 M1 的待检假设；③"边缘引导上采样先不做"→ 改为"连续残差形态零样本为负（E3Stereo），改离散选择形态评估" |
| `memory/experiments.md` | v14 行落真实状态（有数就填，无数写"中止：假设被 2505.14414 否掉"）；补 v11/v13 归档标记 |
| `memory/README.md` | 首屏加"当前主线"指向本文件 |

---

## 3. 健康主线（一页）

```mermaid
flowchart TD
  P["合成预训练<br/>八集 40k 步<br/>6.25h"] --> B["B8 基线"]
  B --> A1["消融评估<br/>零样本 KITTI/ETH3D<br/>+ WMG 稠密GT"]
  B --> FT1["KITTI 微调 3k 步<br/>30min"]
  B --> FT2["Middlebury 微调 50k 步<br/>8h"]
  B --> ZS["ETH3D 零样本<br/>不微调"]
  FT1 --> SUB1["KITTI testing 榜单"]
  FT2 --> SUB2["Middlebury 榜单"]
  ZS --> SUB3["ETH3D testing 榜单"]
  M["M1 / M2 / M3"] --> P2["同配置重训"]
  P2 --> A2["同口径消融"]
  A2 --> D{"≥2×MDE 且两阶段同向?"}
  D -->|是| FT3["微调 + 提榜"]
  D -->|否| STOP["结案，写下负结果"]
```

### 3.1 六个不可变项

1. **基座**：WAFT-Stereo 架构，DAv2-S + LoRA(r8/α16)，3 次 delta 迭代。
2. **预训练数据**：八集（sceneflow / tartanair / crestereo / sintelstereo / vkitti2 / insterero2k / fallingthings / carlahighres）。**不得改成 SceneFlow-only**——WAFT 论文 Table 4 实测该架构仅 SceneFlow 训练时 KITTI-15 D1-all 16.8、ETH3D BP-1-all 71.0，基座直接退化。
3. **预训练超参**：40k 步 / LR 1e-4 / OneCycle / batch 16 / 480×640 / `mixlap_40` / `GRADIENT_LOSS_WEIGHT=0`。
4. **`MAX_DISP`**：消融 **320**（WAFT 论文自身消融即 `Dmax=320`，320 下 41 箱间距 8 px，ETH3D 覆盖 4–5 箱）；对外提交回 **800**。
6. **推理口径（2026-12-11 新增，S0 验收后）**：**主判据统一用整图前向**；分块口径（训练日志那种 `inference(size=CROP_SIZE)`）只作对照行，两者不得混比。实测同一权重整图比区分块高 **0.13–0.22 D1**，且差值随模型而变（官方 +0.134、v12 +0.196、R1-2万 +0.216），比所有模块效应都大；分块的高斯权融合还会把边界效应平均掉，正好打在 M2 上。
5. **单变量**：一次只加一个模块；对照永远是 `B8` 或"上一档通过者"。

### 3.2 三个模块

| 模块 | 靶子 | 插入点 | 第 0 步等价 | 主判据 |
|---|---|---|---|---|
| **M1 序关系融合** | 单目相对深度与绝对视差的错位 | `algorithms/waft.py:294` `delta_proj` 输入 +2 通道 | 新增输入列零初始化 | 序关系一致率 +5 点；KITTI bad@2 / ETH3D BP-1 改善 ≥2×MDE |
| **M2 边界侧别离散选择** | 边缘带 94.5% 的"选错候选" | `waft.py:327` `disp_up` 之后 | 初始 logits 全等 ⇒ 门控 $g=p_{edge}\max(0,c-1/K)=0$ | 候选选对率 +5 点；边界带 bad@3 改善 ≥2×MDE。**启动前须先回答：为何半分辨率 bad@3（3.68）比全分辨率（3.59）更差**（U0 实测，见 research/2026-12-11-cleanup-verification.md §3.3） |
| **M3 多范围候选** | 41 箱单粒度不够 | `waft.py:231-259` 箱中心 + `prob_bins_head` | 细集输出层零初始化 | 候选覆盖真值率（对标当前 61.4%） |

> M4（SRU 多频隐藏态）已撤：Selective-Stereo 已占该格。Selective-IGEV 仅作**历史下限行**，不作 base、不作主对照。

---

## 4. 执行序列（含门禁）

| 步 | 内容 | 训练 | 耗时 | 门禁（不过即停） |
|---|---|---|---|---|
| **S0** | 停线 + 归档（§1、§2） | 无 | 0.5 h | `squeue` 无 v14；`crontab` 无 v14；`pgrep` 无残留 |
| **S1** | 基线数字表：official / v12 / R1 / R2 在 4 个数据集上的细指标 | 无 | 2 h | 每个数据集有 `n_valid`；v12 的 KITTI-15 D1 落在 **3.34±0.03**、official 落在 **3.20±0.03**，否则先查评估口径 |
| **S2a** | 推理端 MDE：同权重换 resize / 分块，各评一次，取 2σ | 无 | 1 h | 给出 KITTI D1、ETH3D BP-1、WMG 边界带 bad@3 三个数的 σ |
| **S2b** | **训练端方差（新增，S0 验收后补）**：①拿 R1-2万 权重重评 3 次；②同配置换 seed 重跑 40k，看 1–2 万步尖峰是否复现 | 40k 步 | 6.25 h | 若轨迹方差 >0.06 D1，则模块判定改为"多 seed 中位数"或"固定步数评估"；若尖峰不复现，S3 的 40k 改为 20k |
| **S3** | 训练 `B8`（八集 + grad=0 + `MAX_DISP=320`） | 40k 步 | 6.25 h | 1 万步时：损失有限、门控/模块未启用则记 0；4 万步后跑 S1 同套评估，形成 B8 行 |
| **S4** | **M1** | 40k 步 | 6.25 h | V0 三步 + V1（序关系一致率 +5 点）不过即停，不跑满 |
| **S5** | **M2** | 40k 步 | 6.25 h | V1（候选选对率 +5 点）不过即停 |
| **S6** | **M3** | 40k 步 | 6.25 h | V1（候选覆盖率）不过即停 |
| **S7** | 通过 V2 的模块：KITTI 微调 3k 步 → 提榜；ETH3D 零样本提榜 | 3k 步 | 0.5 h/次 | 提榜前记录权重 hash 与配置名 |

**并行约束**：S1/S2 可与 S3 并行（都不占训练卡）；S4–S6 串行，一次只改一个模块。

---

## 5. 每步验收口径（远程自检，不必回问）

### 5.1 通用

1. 每个数据集必须报 `n_valid`（有效像素数），缺失即未完成。
2. 报 **All** 为主，Noc/Occ 为辅；**不得只报 Noc**。
3. **禁止 `GT < 192` 掩码**；若代码中存在，需显式关闭并说明。
4. 任何"改善"必须给出 **MDE 倍数**，只写绝对值无效。

### 5.2 S1 基线数字表

| 数据集 | 划分 | 区域 | 指标 |
|---|---|---|---|
| KITTI 2015 | training（200 对） | bg/fg/all | D1、bad@1、bad@2、bad@3、EPE |
| KITTI 2012 | training（194 对） | noc/all | Out-2、Out-3、EPE |
| ETH3D | training 27 景 | noc/all | BP-0.5、BP-1、BP-2、EPE |
| Middlebury | MiddEval3 F/H/Q（有 GT 的划分） | noc/all | BP-2、BP-4、RMSE |
| WMGStereo | 留出 4 景（`10057d6a`/`1026e4c4`/`1094a001`/`10b352dc`） | 有效 | 边界带 bad@1/bad@3、平坦 bad@3、EPE、候选选对率 |

输出：`runs/eval/<tag>.json`，schema 见 `proposals/2026-12-11-baseline-decision.md` §5.2。

### 5.3 S3–S6 每模块必交的 18 项

参数量（新增/总）、延迟（544×960 bf16）、显存峰值、FLOPs、达到基线精度所需步数、第 0 步等价 `max|Δ|`（fp32/bf16）、门控均值（1/1k/10k 步）、改变输出的像素占比、机制中间量（基线→模块）、KITTI-15 D1+bad@2、边界带 bad@3（WMG）、平坦区 bad@3、ETH3D BP-1 all/noc、Midd-H BP-2 all/noc、Δ(合成) 与 Δ(真实) 是否同号、2 seed 的 MDE 比、最差 3 个样例。

**填不满任何一格 → 该模块判失败，不进入下一档。**

---

## 6. 判据与认输（汇总）

| 档 | 检验 | 阈值 | 不过的动作 |
|---|---|---|---|
| V0-1 | 第 0 步等价 | `max|Δ|=0`（fp32 与 bf16） | 修实现 |
| V0-2 | 数值稳健 | 1 万步内非有限 = 0 | 加限幅或 fp32 分支 |
| V0-3 | **模块真的启用** | 训练末门控 >0.1 且改变输出占比 >1% | 判"未启用"，回设计 |
| V1 | 机制中间量 | 相对基线 **+5 点** | 机制未生效，停 |
| V2 | 效应 | 主判据改善 **≥2×MDE**，其余劣化 ≤MDE | 停 |
| V3 | 成本 | 延迟 ≤+25%，显存 ≤+20%，步数 ≤1.5× | 优化或放弃 |
| V4 | 迁移 | Δ(合成) 与 Δ(真实) 同号 | 报为负迁移，不上主线 |

**主判据**（V2 用）：KITTI-15 的 **bad@2 + D1**，与 ETH3D 的 **BP-1**（noc/all）。二者至少一个达标，另一个不劣化。**只看 ETH3D 不得结案。**

---

## 7. 报告模板（三档，写死）

| 档 | 内容 | 用途 |
|---|---|---|
| A 消融表 | `B8` vs `B8+M`，零样本，上述 4 数据集 × 细指标 | **唯一判据来源** |
| B 榜单表 | KITTI testing D1、Middlebury BP-2/RMSE、ETH3D BP-0.5/1/2 | 同榜可比 |
| C 背景行 | PromptStereo / MonSter++ / DEFOM / WAVE / LAS2 / Fast-FS 公开数字 | **标注协议不同，不混比** |

---

## 8. 不做清单

| 不做 | 理由 |
|---|---|
| 在 WAFT 上再加"零初始化残差小模块" | 五轮 20 万步换 0.02–0.14，低于未测噪声底 |
| 换 DA3 / MoGe-2 骨干 | 全行业 SOTA 用 DAv2 系列；换家族会同时改骨干与预训练数据，无法归因 |
| 边界修正式连续残差 | E3Stereo 自报零样本全面变差 0.21–0.59 个百分点 |
| SceneFlow-only 预训练 | WAFT 架构直接退化到 D1 16.8 |
| 在微调过的划分上报指标 | 同一套题用答案，`decisions.md` 已禁 |
| M4（SRU 变体） | Selective-Stereo 已占该格 |
| 生成式 / 扩散细化 | 收益与成本不可分离，且与批量评估冲突 |
| 以数据实验或测量学为主线 | 与本轮模块级任务性质不符 |

---

## 9. 待核（阻塞项按优先级）

| # | 事项 | 谁答 |
|---|---|---|
| 1 | **R1 / R2 是什么配置？KITTI-15 D1 / ETH3D BP-1 是多少？** | 远程/团队。决定 S1 是否有现成八集对照 |
| 2 | 八集总对数（与 SynLarge 3.3M 的差距） | 远程。决定零样本离 WAFT 论文多远 |
| 3 | 三个榜单的提交账号与格式 | 远程。`submission.py` 已支持，需确认服务器接受 |
| 4 | Middlebury 微调所需的"真实+合成混合"清单（WAFT 引了 9 个来源） | 远程。数据不全需在报告声明 |
| 5 | WAFT-Stereo 的引用列表里有无 2026 年在它上面加模块的工作 | 设计侧。关系到 M1/M2 的"首创"是否成立 |
| 6 | v12 的 1/2/3 万步 checkpoint 是否还在 | 远程。用于"早停是否更好"的旁证（零训练） |

---

## 10. 一句话

**先把会自动抢占 GPU 的旧线路彻底切断（§1.1 是重点），把旧产物归档而不是删除，然后在 `B8` 这一条线上，用 M1 → M2 → M3 的顺序做单变量实验；每一步在 1 万步就能判生死，通过者才去花 30 分钟做 KITTI 微调并提榜。**