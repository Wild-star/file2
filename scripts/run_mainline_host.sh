#!/bin/bash
# 主线自动托管：B8 已训完 → S1 同口径给 B8 打表 → V0 → 训 M1。
# 占卡被收掉则等下一张 a100-hold 续。不 scancel。不碰 v14。一次只占一份 4 卡。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs/mainline logs
MARK="$ROOT/logs/mainline"
LOG="$ROOT/logs/waft-mainline-host.out"
B8="$ROOT/ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth"
M1_LATEST="$ROOT/ckpts/SynLarge/DAv2S-4-m1/42/checkpoint_latest.pth"
M1_40K="$ROOT/ckpts/SynLarge/DAv2S-4-m1/42/step_040000.pth"

log() { echo "$* $(date)" | tee -a "$LOG"; }

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

gpu_busy() {
  pgrep -af 'main.py --num-gpus 4 --config-file' | grep -v grep >/dev/null
}

eval_b8_s1() {
  local hold="$1"
  local out="$ROOT/logs/waft-s1-b8.out"
  local err="$ROOT/logs/waft-s1-b8.err"
  echo "HOST_B8_S1_BEGIN hold=$hold $(date)" | tee -a "$out" "$LOG"
  srun --jobid="$hold" --overlap --kill-on-bad-exit=1 \
    -N 1 --ntasks=1 --gres=gpu:NVIDIAA100-PCIE-40GB:4 -c 20 --mem=50G \
    bash -lc "
      cd $ROOT
      source /public/home/tangzili/conda3/etc/profile.d/conda.sh
      conda activate waft-stereo-xf
      export WANDB_MODE=offline PYTHONUNBUFFERED=1
      export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
      export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
      export NCCL_IB_DISABLE=1 NCCL_SOCKET_IFNAME=^lo,docker0,virbr0
      echo host=\$(hostname) date=\$(date) name=b8_40k
      python main.py --num-gpus 4 --eval-only --config-file configs/eval/s1-baseline.yaml \
        --ckpt $B8 --seed 42 CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2
    " >>"$out" 2>>"$err"
  local ex=$?
  echo "HOST_B8_S1_DONE exit=$ex $(date)" | tee -a "$out" "$LOG"
  if [ "$ex" -eq 0 ]; then
    touch "$MARK/b8_s1.done"
  fi
  return "$ex"
}

run_m1() {
  local hold="$1"
  bash "$ROOT/scripts/run_module_pipeline.sh" m1 "$hold"
  local ex=$?
  if grep -q 'Training done' "$ROOT/logs/waft-m1-srun.out" 2>/dev/null; then
    touch "$MARK/m1.done"
  fi
  if grep -q 'kill training' "$ROOT/logs/waft-m1-srun.out" 2>/dev/null; then
    touch "$MARK/m1.killed"
    log "HOST_M1_KILLED"
    return 1
  fi
  return "$ex"
}

log "HOST_START"

if [ -f "$MARK/m1.done" ] || [ -f "$M1_40K" ]; then
  log "HOST_IDLE M1 already finished"
  exit 0
fi
if [ -f "$MARK/m1.killed" ]; then
  log "HOST_STOP M1 killed earlier; do not auto-restart"
  exit 1
fi
if [ ! -f "$B8" ]; then
  log "HOST_FAIL B8 40k missing"
  exit 1
fi

while true; do
  if [ -f "$MARK/m1.done" ] || [ -f "$M1_40K" ]; then
    log "HOST_DONE M1 40k on disk"
    exit 0
  fi
  if [ -f "$MARK/m1.killed" ]; then
    log "HOST_STOP M1 killed"
    exit 1
  fi
  if gpu_busy; then
    sleep 60
    continue
  fi
  HOLD="$(running_hold || true)"
  if [ -z "${HOLD:-}" ]; then
    log "HOST_WAIT_HOLD"
    sleep 60
    continue
  fi
  if [ ! -f "$MARK/b8_s1.done" ]; then
    eval_b8_s1 "$HOLD" || { sleep 30; continue; }
    continue
  fi
  log "HOST_M1 hold=$HOLD"
  run_m1 "$HOLD" || true
  sleep 15
done
