#!/bin/bash
# v14 自动执行：短程确认损失有限，然后在当前占卡上开 4 万步。
# 占卡被收掉且训练没结束时，等下一张 a100-hold 起来，从 checkpoint_latest 续训。
# 不取消任何占卡。失败时打出 V14_SMOKE_FAIL / V14_DIVERGED，留给巡检处理。
set -u
# MASTER-PLAN §1.1：切断自动续训。v14 已停，禁止再等下一张占卡续 checkpoint_latest。
echo "STOPPED_BY_MASTER_PLAN $(date) see memory/MASTER-PLAN.md §1.1" >&2
exit 1
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs datasets
ln -sfn /public/home/tangzili/stereo/datasets/sceneflow datasets/sceneflow
ln -sfn /public/home/tangzili/stereo/datasets/InStereo2K datasets/InStereo2K
ln -sfn /public/home/tangzili/stereo/datasets/TartanAir datasets/TartanAir

CKPT_DIR="$ROOT/ckpts/SynLarge/DAv2S-4-scale-v14/42"
FULL_LOG="$ROOT/logs/waft-v14-srun.out"
FULL_ERR="$ROOT/logs/waft-v14-srun.err"
SMOKE_LOG="$ROOT/logs/waft-v14-smoke.out"
SMOKE_ERR="$ROOT/logs/waft-v14-smoke.err"

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

train_alive() {
  pgrep -af 'main.py --num-gpus 4 --config-file configs/SynLarge/DAv2S-4-scale-v14' | grep -v grep >/dev/null
}

run_train() {
  local hold="$1"
  local config="$2"
  local out="$3"
  local err="$4"
  shift 4
  local extra="$*"
  srun --jobid="$hold" --overlap --kill-on-bad-exit=1 \
    -N 1 --ntasks=1 --gres=gpu:NVIDIAA100-PCIE-40GB:4 -c 20 --mem=50G \
    bash -lc "
      cd $ROOT
      source /public/home/tangzili/conda3/etc/profile.d/conda.sh
      conda activate waft-stereo-xf
      export WANDB_MODE=offline PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
      export NCCL_TIMEOUT_MINUTES=180 NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
      echo host=\$(hostname) date=\$(date) hold=$hold
      nvidia-smi -L
      python scripts/check_scale_field.py || exit 1
      python main.py --num-gpus 4 --config-file $config --seed 42 \
        CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2 $extra
    " >>"$out" 2>>"$err"
}

echo "V14_PIPELINE_START $(date)"

if train_alive; then
  echo "V14_ALREADY_RUNNING"
  exit 0
fi

HOLD="$(running_hold || true)"
if [ -z "${HOLD:-}" ]; then
  echo "V14_SMOKE_FAIL no running hold"
  exit 1
fi

echo "V14_SMOKE_START hold=$HOLD $(date)"
: >"$SMOKE_LOG"
: >"$SMOKE_ERR"
run_train "$HOLD" configs/SynLarge/DAv2S-4-scale-v14-smoke.yaml "$SMOKE_LOG" "$SMOKE_ERR" || true

if grep -q 'kill training: non-finite' "$SMOKE_LOG" || grep -q 'Traceback' "$SMOKE_ERR"; then
  echo "V14_SMOKE_FAIL $(date)"
  exit 1
fi
if ! grep -q 'Training done' "$SMOKE_LOG"; then
  echo "V14_SMOKE_FAIL training did not finish $(date)"
  exit 1
fi
if ! grep -q 'step 200 loss' "$SMOKE_LOG"; then
  echo "V14_SMOKE_FAIL missing finite loss line $(date)"
  exit 1
fi
echo "V14_SMOKE_OK $(date)"

while true; do
  if grep -q 'Training done' "$FULL_LOG" 2>/dev/null; then
    echo "V14_TRAIN_DONE $(date)"
    exit 0
  fi
  if grep -q 'kill training: non-finite' "$FULL_LOG" 2>/dev/null; then
    echo "V14_DIVERGED $(date)"
    exit 1
  fi
  if train_alive; then
    sleep 60
    continue
  fi
  HOLD="$(running_hold || true)"
  if [ -z "${HOLD:-}" ]; then
    echo "V14_WAIT_HOLD $(date)"
    sleep 60
    continue
  fi
  EXTRA=""
  LATEST="$CKPT_DIR/checkpoint_latest.pth"
  if [ -f "$LATEST" ]; then
    EXTRA="SOLVER.RESUME $LATEST SOLVER.NO_RESUME_OPTIMIZER False"
    echo "V14_RESUME $LATEST hold=$HOLD $(date)"
  else
    echo "V14_FRESH hold=$HOLD $(date)"
  fi
  run_train "$HOLD" configs/SynLarge/DAv2S-4-scale-v14.yaml "$FULL_LOG" "$FULL_ERR" $EXTRA || true
  if grep -q 'Traceback' "$FULL_ERR"; then
    echo "V14_DIVERGED traceback $(date)"
    exit 1
  fi
  echo "V14_SRUN_EXIT hold=$HOLD $(date)"
done
