#!/bin/bash
# S0 诊断完立刻在同一张 a100-hold 上开 S1（R2 蒸馏）。不新占卡。
set -u
echo "STOPPED_BY_MASTER_PLAN $(date) R2 done; do not auto-restart. see memory/MASTER-PLAN.md" >&2
exit 1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs runs/eval/s0

CKPT_DIR="$ROOT/ckpts/SynLarge/DAv2S-4-distill-r2/42"
FULL_LOG="$ROOT/logs/waft-r2-srun.out"
FULL_ERR="$ROOT/logs/waft-r2-srun.err"
S0_LOG="$ROOT/logs/waft-s0.out"
S0_ERR="$ROOT/logs/waft-s0.err"
CONFIG="configs/SynLarge/DAv2S-4-distill-r2.yaml"
PIPE_LOG="$ROOT/logs/waft-s0-r2-pipeline.out"

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

train_alive() {
  pgrep -af 'main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-distill-r2' | grep -v grep >/dev/null
}

run_s0() {
  local hold="$1"
  srun --jobid="$hold" --overlap --kill-on-bad-exit=1 \
    -N 1 --ntasks=1 --gres=gpu:NVIDIAA100-PCIE-40GB:4 -c 20 --mem=50G \
    bash -lc "
      cd $ROOT
      source /public/home/tangzili/conda3/etc/profile.d/conda.sh
      conda activate waft-stereo-xf
      export WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      export PYTHONPATH=$ROOT:\$PYTHONPATH
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
      export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
      echo host=\$(hostname) date=\$(date) hold=$hold S0_START
      nvidia-smi -L
      python scripts/diag_s0_gates.py
      for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=\$i python scripts/diag_s0_kitti.py --shard \$i --shards 4 &
      done
      wait
      python scripts/diag_s0_kitti.py --merge --shards 4
      echo S0_DONE \$(date)
    " >>"$S0_LOG" 2>>"$S0_ERR"
}

run_train() {
  local hold="$1"
  shift
  local extra="$*"
  srun --jobid="$hold" --overlap --kill-on-bad-exit=1 \
    -N 1 --ntasks=1 --gres=gpu:NVIDIAA100-PCIE-40GB:4 -c 20 --mem=50G \
    bash -lc "
      cd $ROOT
      source /public/home/tangzili/conda3/etc/profile.d/conda.sh
      conda activate waft-stereo-xf
      export WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
      export NCCL_TIMEOUT_MINUTES=180 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
      echo host=\$(hostname) date=\$(date) hold=$hold
      nvidia-smi -L
      python main.py --num-gpus 4 --config-file $CONFIG --seed 42 \
        CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2 $extra
    " >>"$FULL_LOG" 2>>"$FULL_ERR"
}

{
  echo "S0R2_PIPELINE_START $(date)"
  HOLD="$(running_hold || true)"
  if [ -z "${HOLD:-}" ]; then
    echo "S0R2_WAIT_HOLD $(date)"
    while [ -z "${HOLD:-}" ]; do
      sleep 60
      HOLD="$(running_hold || true)"
      echo "S0R2_WAIT_HOLD $(date)"
    done
  fi
  echo "S0_BEGIN hold=$HOLD $(date)"
  run_s0 "$HOLD" || true
  if grep -q 'S0_DONE' "$S0_LOG" 2>/dev/null; then
    echo "S0_OK $(date)"
  else
    echo "S0_FAIL $(date)"
    tail -40 "$S0_ERR" || true
  fi

  if train_alive; then
    echo "R2_ALREADY_RUNNING"
    exit 0
  fi
  if grep -q 'Training done' "$FULL_LOG" 2>/dev/null; then
    echo "R2_TRAIN_DONE $(date)"
    exit 0
  fi

  while true; do
    if grep -q 'Training done' "$FULL_LOG" 2>/dev/null; then
      echo "R2_TRAIN_DONE $(date)"
      exit 0
    fi
    if grep -q 'kill training: non-finite' "$FULL_LOG" 2>/dev/null; then
      echo "R2_DIVERGED $(date)"
      exit 1
    fi
    if train_alive; then
      sleep 60
      continue
    fi
    HOLD="$(running_hold || true)"
    if [ -z "${HOLD:-}" ]; then
      echo "R2_WAIT_HOLD $(date)"
      sleep 60
      continue
    fi
    EXTRA=""
    LATEST="$CKPT_DIR/checkpoint_latest.pth"
    if [ -f "$LATEST" ]; then
      EXTRA="SOLVER.RESUME $LATEST SOLVER.NO_RESUME_OPTIMIZER False"
      echo "R2_RESUME $LATEST hold=$HOLD $(date)"
    else
      echo "R2_FRESH hold=$HOLD $(date)"
    fi
    run_train "$HOLD" $EXTRA || true
    if grep -q 'Traceback' "$FULL_ERR"; then
      echo "R2_DIVERGED traceback $(date)"
      exit 1
    fi
    echo "R2_SRUN_EXIT hold=$HOLD $(date)"
  done
} >>"$PIPE_LOG" 2>&1
