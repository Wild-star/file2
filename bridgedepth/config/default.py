from .config import CfgNode as CN

# NOTE: given the new config system
# we will stop adding new functionalities to default CfgNode

# -----------------------------------------------------------------------------
# Convention about Training / Test specific parameters
# ------------------------------------------------------------------------------
# Whenever an argument can be either used for training or for testing, the
# corresponding name will be post-fixed by a _TRAIN for a training parameter,
# or _TEST for a test-specific parameter.
# For example, the number of images during training will be
# IMAGES_PER_BATCH_TRAIN, while the number of images for testing will be
# IMAGES_PER_BATCH_TEST

# -----------------------------------------------------------------------------
# Config definition
# ------------------------------------------------------------------------------

_CN = CN()

# The version number, to upgrade from old config to new ones if any
# changes happen. It's recommended to keep a VERSION in your config file.
_CN.VERSION = 2

# ---------------------------------------------------------------------------- #
# Model
# ---------------------------------------------------------------------------- #
_CN.ALGORITHM = "waft"

_CN.WAFT = CN()
_CN.WAFT.FEATURE_ENCODER = CN()
_CN.WAFT.FEATURE_ENCODER.TYPE = "dinov3"
_CN.WAFT.FEATURE_ENCODER.ARCH = "vits"
_CN.WAFT.FEATURE_ENCODER.LORA_RANK = None
_CN.WAFT.FEATURE_ENCODER.LORA_ALPHA = None
_CN.WAFT.FEATURE_ENCODER.CKPT = "ckpts/da3/model.safetensors"
_CN.WAFT.STITCH = CN()
_CN.WAFT.STITCH.ENABLED = False
# 冻结官方教师蒸馏（DKT）。默认关。合成集 GT 几乎全密，
# INVALID_ONLY=False 表示对全部像素拉向教师。
_CN.WAFT.DISTILL = CN()
_CN.WAFT.DISTILL.ENABLED = False
_CN.WAFT.DISTILL.WEIGHT = 0.1
_CN.WAFT.DISTILL.TEACHER_CKPT = "ckpts/official/SynLarge/DAv2S-4.pth"
_CN.WAFT.DISTILL.INVALID_ONLY = False
_CN.WAFT.ITERATIVE_MODULE = CN()
_CN.WAFT.MAX_DISP = 320
_CN.WAFT.LOSS = None
# 分类档间距：linear=官方均匀；log=固定对数；adaptive=AdaBins 图自适应档宽
_CN.WAFT.BIN_SPACING = "linear"
# ZoeDepth inverse attractors on bin centers; gain=0 at init → identity
_CN.WAFT.BIN_ATTRACTORS = False
# ZoeDepth log-binomial mix on bin probabilities; gain=0 at init → softmax
_CN.WAFT.LOG_BINOMIAL = False
# DORN ordinal mix on bin probabilities; gain=0 at init → softmax
_CN.WAFT.ORDINAL_BINS = False
# GMA (Jiang et al., ICCV 2021): appearance-attn over motion; last 1x1 zero-init
_CN.WAFT.GMA = False
_CN.WAFT.GMA_HEADS = 4
_CN.WAFT.GMA_POOL = 4
# Frozen mono shape × low-freq scale/shift + bounded residual. Last convs are
# zero-init, so the correction is 0 and step 0 matches the official update.
_CN.WAFT.SCALE_FIELD = False
_CN.WAFT.SCALE_FIELD_BOUND = 1.0
_CN.WAFT.SCALE_FIELD_POOL = 8
# tanh bounds. scale_lim 0.5 keeps the multiplier in about [0.61, 1.65].
_CN.WAFT.SCALE_FIELD_SCALE_LIM = 0.5
_CN.WAFT.SCALE_FIELD_SHIFT_LIM = 16.0
_CN.WAFT.SCALE_FIELD_R_MAX = 400.0
_CN.WAFT.GRADIENT_LOSS_WEIGHT = 0.5   # 升级3：梯度匹配损失权重（0 = 关闭）

_CN.WAFT.ITERATIVE_MODULE.TASK = []

_CN.WAFT.ITERATIVE_MODULE.PROP_ITER = CN()
_CN.WAFT.ITERATIVE_MODULE.PROP_ITER.TYPE = None
_CN.WAFT.ITERATIVE_MODULE.PROP_ITER.ARCH = None
_CN.WAFT.ITERATIVE_MODULE.PROP_ITER.LORA_RANK = None
_CN.WAFT.ITERATIVE_MODULE.PROP_ITER.LORA_ALPHA = None
_CN.WAFT.ITERATIVE_MODULE.PROP_ITER.PATCH_SIZE = None

_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER = CN()
_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER.TYPE = None
_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER.ARCH = None
_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER.LORA_RANK = None
_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER.LORA_ALPHA = None
_CN.WAFT.ITERATIVE_MODULE.DELTA_ITER.PATCH_SIZE = None

# ---------------------------------------------------------------------------- #
# FusionWarp 融合模块（缝合到 WAFT；ENABLED=False 时完全等价原版）
# ---------------------------------------------------------------------------- #
_CN.WAFT.FUSION = CN()
_CN.WAFT.FUSION.ENABLED = False
# 注入无聚合相关锚（方向1）
_CN.WAFT.FUSION.USE_ANCHOR = True
# 用 GlobalMatcher 全范围相关直接回归替换 bins 分类初始视差（方向2）
_CN.WAFT.FUSION.USE_GLOBAL_INIT = False
# 用 GatedFusion 门控融合「局部相关锚」与「全局上下文 g_feat」（深度融合，隐含 USE_ANCHOR）
_CN.WAFT.FUSION.USE_GATED_FUSION = False
# 升级1（DPI）：用 DAv2 单目深度做视差 warm start（仅 dav2 encoder 生效）
_CN.WAFT.FUSION.USE_DPI = False
# 锚类型："corr"（无聚合相关，推荐）| "gev"（可分离 3D 聚合，对抗性消融对照）
_CN.WAFT.FUSION.ANCHOR_KIND = "corr"
# 匹配分支（方向3）通道数，输出 1/4 分辨率
_CN.WAFT.FUSION.MATCH_CH = 32
# SparseCorrAnchor 窄带半径 / 分组数
_CN.WAFT.FUSION.CORR_RADIUS = 4
_CN.WAFT.FUSION.CORR_GROUPS = 8
_CN.WAFT.FUSION.CORR_MULTI_SCALE = False   # 升级2：True 时 1/4+1/8 多尺度相关锚
# GEVCostAnchor 参数（仅 ANCHOR_KIND="gev" 生效）
_CN.WAFT.FUSION.GEV_AGG_KIND = "sep3d"   # "sep3d" | "full3d"
_CN.WAFT.FUSION.GEV_K = 9
_CN.WAFT.FUSION.GEV_R = 8
# GlobalMatcher 参数（仅 USE_GLOBAL_INIT=True 生效）
_CN.WAFT.FUSION.GM_HEADS = 4
_CN.WAFT.FUSION.GM_NDISP = None          # None = MAX_DISP // 8
# v3 补充式 GWCE 旁路（WAVE GWCE + PCW）；开 GWCE 时 waft 会关掉替换式三件套
_CN.WAFT.FUSION.GWCE_ENABLED = False
_CN.WAFT.FUSION.GWCE_CORR = True
_CN.WAFT.FUSION.GWCE_WARP = True
_CN.WAFT.FUSION.GWCE_DISP_PRIOR = True
_CN.WAFT.FUSION.LRC_ENABLED = False
# 分类步一次 1D 极线体（MatchingBranch），不进迭代
_CN.WAFT.FUSION.INIT_COST_ENABLED = False
_CN.WAFT.FUSION.INIT_COST_SAMPLES = 64
_CN.WAFT.FUSION.INIT_COST_GROUPS = 8
_CN.WAFT.FUSION.TRAIN_ONLY_INIT_COST = False
_CN.WAFT.FUSION.DISP_PRIOR_KERNEL = 7
_CN.WAFT.FUSION.FUSION_CH = 32
_CN.WAFT.FUSION.GATE_ZERO_INIT = True

# ---------------------------------------------------------------------------- #
# Dataset and data augmentation
# ---------------------------------------------------------------------------- #
_CN.DATASETS = CN()
# List of dataset name for training
_CN.DATASETS.TRAIN = ["sceneflow"]
_CN.DATASETS.MUL = [-1]
# List of dataset name for testing
_CN.DATASETS.TEST = ["things"]
# Image gamma
_CN.DATASETS.IMG_GAMMA = None
# Color saturation
_CN.DATASETS.SATURATION_RANGE = [0, 1.4]
# Flip the images horizontally or vertically, valid choice [False, 'h', 'v']
_CN.DATASETS.DO_FLIP = False
# Re-scale the image randomly
_CN.DATASETS.SPATIAL_SCALE = [-0.2, 0.4]
# Simulate imperfect rectification
_CN.DATASETS.YJITTER = False
# Image size for training
_CN.DATASETS.CROP_SIZE = [368, 784]
_CN.DATASETS.DIVIS_BY = 16

# ---------------------------------------------------------------------------- #
# Dataset and data augmentation
# ---------------------------------------------------------------------------- #
_CN.DATALOADER = CN()
# Number of data loading threads
_CN.DATALOADER.NUM_WORKERS = 4

# ---------------------------------------------------------------------------- #
# Solver
# ---------------------------------------------------------------------------- #
_CN.SOLVER = CN()

_CN.SOLVER.MIX_PRECISION = False
_CN.SOLVER.MAX_ITER = 300000

_CN.SOLVER.BASE_LR = 0.0005

# Save a checkpoint after every this number of iterations
_CN.SOLVER.CHECKPOINT_PERIOD = 100000
_CN.SOLVER.LATEST_CHECKPOINT_PERIOD = 1000

# Number of images per batch across all machines. This is also the number
# of training images per step (i.e. per iteration). If we use 16 GPUs
# and IMS_PER_BATCH = 32, each GPU will see 2 images per batch.
_CN.SOLVER.IMS_PER_BATCH = 8

# Gradient clipping
_CN.SOLVER.GRAD_CLIP = 1.0

# resume from pretrain model for finetuning or resuming from terminated training
_CN.SOLVER.RESUME = None
_CN.SOLVER.NO_RESUME_OPTIMIZER = False

# Maximum disparity for training,
# ground truth disparities exceed than this threshold will be ignored for loss computation
_CN.SOLVER.MAX_DISP = 192

# Loss type used in cost aggregation and refinement
_CN.SOLVER.LOSS_TYPE = "L1"

# ---------------------------------------------------------------------------- #
# Specific test options
# ---------------------------------------------------------------------------- #
_CN.TEST = CN()
# The period (in terms of steps) to evaluate the model during training.
# Set to 0 to disable.
_CN.TEST.EVAL_PERIOD = 20000
_CN.TEST.EVAL_AT_START = False
# 验证 EPE 比开训基线差过该值则停（0=关闭）
_CN.TEST.KILL_IF_EPE_WORSE_THAN_START = 0.0
_CN.TEST.KILL_IF_EPE_ABOVE = 0.0
# Threshold for metric computation for testing
_CN.TEST.EVAL_THRESH = [['1.0', '3.0']]
# Maximum disparity for metric computation mask
_CN.TEST.EVAL_MAX_DISP = [1000]
# Whether use only valid pixels in evaluation
_CN.TEST.EVAL_ONLY_VALID = [True]

# ---------------------------------------------------------------------------- #
# Misc options
# ---------------------------------------------------------------------------- #
# Benchmark different cudnn algorithms.
# If input images have very different sizes, this option will have large overhead
# for about 10k iterations. It usually hurts total time, but can benefit for certain models.
# If input images have the same of similar sizes, benchmark is often helpful.
_CN.CUDNN_BENCHMARK = True


def export_model_config(cfg: CN) -> CN:
    model_config = CN()
    fields = ["ALGORITHM"]
    for fld in fields:
        setattr(model_config, fld, getattr(cfg, fld))
    return model_config.clone()
