#!/bin/bash
# S3：训 B8（八集 + grad=0 + MAX_DISP=320）。模块对照的唯一基线。
# 占卡被收掉且未跑完时，等下一张 a100-hold 从 checkpoint_latest 续。
# 不 scancel 任何占卡。1 万步 Things EPE>1.20 由配置杀死。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

CKPT_DIR="$ROOT/ckpts/SynLarge/DAv2S-4-b8/42"
FULL_LOG="$ROOT/logs/waft-b8-srun.out"
FULL_ERR="$ROOT/logs/waft-b8-srun.err"
CONFIG="configs/SynLarge/DAv2S-4-b8.yaml"

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

train_alive() {
  pgrep -af 'main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-b8' | grep -v grep >/dev/null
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
      export WANDB_MODE=offline PYTHONUNBUFFERED=1
      export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
      export NCCL_TIMEOUT_MINUTES=180 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
      echo host=\$(hostname) date=\$(date) hold=$hold
      nvidia-smi -L
      python main.py --num-gpus 4 --config-file $CONFIG --seed 42 \
        CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2 $extra
    " >>"$FULL_LOG" 2>>"$FULL_ERR"
}

echo "B8_PIPELINE_START $(date)" | tee -a "$FULL_LOG"

if train_alive; then
  echo "B8_ALREADY_RUNNING"
  exit 0
fi

while true; do
  if grep -q 'Training done' "$FULL_LOG" 2>/dev/null; then
    echo "B8_TRAIN_DONE $(date)" | tee -a "$FULL_LOG"
    exit 0
  fi
  if grep -q 'kill training:' "$FULL_LOG" 2>/dev/null; then
    echo "B8_KILLED $(date)" | tee -a "$FULL_LOG"
    exit 1
  fi
  if train_alive; then
    sleep 60
    continue
  fi
  HOLD="$(running_hold || true)"
  if [ -z "${HOLD:-}" ]; then
    echo "B8_WAIT_HOLD $(date)" | tee -a "$FULL_LOG"
    sleep 60
    continue
  fi
  EXTRA=""
  LATEST="$CKPT_DIR/checkpoint_latest.pth"
  if [ -f "$LATEST" ]; then
    EXTRA="SOLVER.RESUME $LATEST SOLVER.NO_RESUME_OPTIMIZER False"
    echo "B8_RESUME $LATEST hold=$HOLD $(date)" | tee -a "$FULL_LOG"
  else
    echo "B8_FRESH hold=$HOLD $(date)" | tee -a "$FULL_LOG"
  fi
  run_train "$HOLD" $EXTRA || true
  sleep 15
done
