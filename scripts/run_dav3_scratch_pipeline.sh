#!/bin/bash
# DA3 结构从零全量训练：不加载官方立体权重。40 万步。
# 占卡被收掉且训练没结束时，等下一张 a100-hold，从 checkpoint_latest 续训。
set -u
echo "STOPPED_BY_MASTER_PLAN $(date) DA3 scratch closed; see memory/MASTER-PLAN.md" >&2
exit 1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

CKPT_DIR="$ROOT/ckpts/SynLarge/DAv3S-4-scratch/42"
FULL_LOG="$ROOT/logs/waft-dav3-scratch-srun.out"
FULL_ERR="$ROOT/logs/waft-dav3-scratch-srun.err"
CONFIG="configs/SynLarge/DAv3S-4-scratch.yaml"

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

train_alive() {
  pgrep -af 'main.py --num-gpus 4 --config-file configs/SynLarge/DAv3S-4-scratch' | grep -v grep >/dev/null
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

echo "SCRATCH_PIPELINE_START $(date)"

if train_alive; then
  echo "SCRATCH_ALREADY_RUNNING"
  exit 0
fi

while true; do
  if grep -q 'Training done' "$FULL_LOG" 2>/dev/null; then
    echo "SCRATCH_TRAIN_DONE $(date)"
    exit 0
  fi
  if grep -q 'kill training: non-finite' "$FULL_LOG" 2>/dev/null; then
    echo "SCRATCH_DIVERGED $(date)"
    exit 1
  fi
  if train_alive; then
    sleep 60
    continue
  fi
  HOLD="$(running_hold || true)"
  if [ -z "${HOLD:-}" ]; then
    echo "SCRATCH_WAIT_HOLD $(date)"
    sleep 60
    continue
  fi
  EXTRA=""
  LATEST="$CKPT_DIR/checkpoint_latest.pth"
  if [ -f "$LATEST" ]; then
    EXTRA="SOLVER.RESUME $LATEST SOLVER.NO_RESUME_OPTIMIZER False"
    echo "SCRATCH_RESUME $LATEST hold=$HOLD $(date)"
  else
    echo "SCRATCH_FRESH hold=$HOLD $(date)"
  fi
  run_train "$HOLD" $EXTRA || true
  if grep -q 'Traceback' "$FULL_ERR"; then
    echo "SCRATCH_DIVERGED traceback $(date)"
    exit 1
  fi
  echo "SCRATCH_SRUN_EXIT hold=$HOLD $(date)"
done
