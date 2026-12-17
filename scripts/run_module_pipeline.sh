#!/bin/bash
# S4–S6：一次一个模块。默认不开。必须 B8 4 万步已在盘。
# 用法：bash scripts/run_module_pipeline.sh m1 [hold_id]
# 1 万步 Things EPE>1.20 由配置杀死。V0 先跑 scripts/check_module_v0.py。
set -u
MOD="${1:-}"
if [ -z "$MOD" ]; then
  echo "usage: $0 m1|m2|m3 [hold]" >&2
  exit 2
fi
case "$MOD" in
  m1|m2|m3) ;;
  *) echo "MODULE_FAIL unknown $MOD" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
B8="$ROOT/ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth"
if [ ! -f "$B8" ]; then
  echo "MODULE_BLOCKED B8 missing: $B8" >&2
  exit 1
fi
if [ "$MOD" = "m3" ]; then
  echo "MODULE_BLOCKED m3 not implemented" >&2
  exit 1
fi

HOLD="${2:-}"
if [ -z "$HOLD" ]; then
  HOLD="$(squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}')"
fi
if [ -z "${HOLD:-}" ]; then
  echo "MODULE_FAIL no running a100-hold" >&2
  exit 1
fi

if pgrep -af "main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-b8" | grep -v grep >/dev/null; then
  echo "MODULE_BLOCKED B8 still training; do not overlap" >&2
  exit 1
fi

mkdir -p logs
CONFIG="configs/SynLarge/DAv2S-4-${MOD}.yaml"
CKPT_DIR="$ROOT/ckpts/SynLarge/DAv2S-4-${MOD}/42"
OUT="$ROOT/logs/waft-${MOD}-srun.out"
ERR="$ROOT/logs/waft-${MOD}-srun.err"
echo "MODULE_START $MOD hold=$HOLD $(date)" | tee -a "$OUT"

EXTRA=""
LATEST="$CKPT_DIR/checkpoint_latest.pth"
if [ -f "$LATEST" ]; then
  EXTRA="SOLVER.RESUME $LATEST SOLVER.NO_RESUME_OPTIMIZER False"
fi

srun --jobid="$HOLD" --overlap --kill-on-bad-exit=1 \
  -N 1 --ntasks=1 --gres=gpu:NVIDIAA100-PCIE-40GB:4 -c 20 --mem=50G \
  bash -lc "
    cd $ROOT
    source /public/home/tangzili/conda3/etc/profile.d/conda.sh
    conda activate waft-stereo-xf
    export WANDB_MODE=offline PYTHONUNBUFFERED=1
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
    python scripts/check_module_v0.py --config-file $CONFIG --ckpt $B8
    python main.py --num-gpus 4 --config-file $CONFIG --seed 42 \
      CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2 $EXTRA
  " >>"$OUT" 2>>"$ERR"
echo "MODULE_DONE $MOD exit=$? $(date)" | tee -a "$OUT"
