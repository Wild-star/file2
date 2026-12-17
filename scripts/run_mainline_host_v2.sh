#!/bin/bash
# 托管 v2：只评测。B8/M1 已训完。等 a100-hold 变 R 后按 H1→H5。
# 不重训、不开 M2、不 scancel、不另交 4 卡。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
MARK="$ROOT/logs/mainline"
LOG="$ROOT/logs/waft-host-v2.out"
mkdir -p "$MARK" logs

B8="$ROOT/ckpts/SynLarge/DAv2S-4-b8/42/step_040000.pth"
M1_10="$ROOT/ckpts/SynLarge/DAv2S-4-m1/42/step_010000.pth"
M1_40="$ROOT/ckpts/SynLarge/DAv2S-4-m1/42/step_040000.pth"

log() { echo "$* $(date)" | tee -a "$LOG"; }

running_hold() {
  squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}'
}

gpu_busy() {
  pgrep -af 'main.py --num-gpus 4' | grep -v grep >/dev/null
}

eval_job() {
  local tag="$1" cfg="$2" ckpt="$3" hold="$4"
  local out="$ROOT/logs/eval-${tag}.out"
  local err="$ROOT/logs/eval-${tag}.err"
  log "HOST_EVAL_BEGIN $tag hold=$hold"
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
      echo host=\$(hostname) date=\$(date) tag=$tag
      python main.py --num-gpus 4 --eval-only --config-file $cfg \
        --ckpt $ckpt --seed 42 CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2
    " >>"$out" 2>>"$err"
  local ex=$?
  log "HOST_EVAL_DONE $tag exit=$ex"
  return "$ex"
}

need() {
  local f="$1"
  [ -f "$f" ] || { log "HOST_FAIL missing $f"; exit 1; }
}

need "$B8"
need "$M1_10"
need "$M1_40"
log "HOST_V2_START"

while true; do
  if [ -f "$MARK/h5.done" ]; then
    log "HOST_V2_IDLE all H1-H5 done"
    exit 0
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

  if [ ! -f "$MARK/h1.done" ]; then
    eval_job h1-b8-320 configs/eval/s1-dmax320.yaml "$B8" "$HOLD" && touch "$MARK/h1.done"
    continue
  fi
  if [ ! -f "$MARK/h2.done" ]; then
    eval_job h2-m1-10k configs/eval/s1-dmax320-m1.yaml "$M1_10" "$HOLD" && touch "$MARK/h2.done"
    continue
  fi
  if [ ! -f "$MARK/h3.done" ]; then
    eval_job h3-m1-40k configs/eval/s1-dmax320-m1.yaml "$M1_40" "$HOLD" && touch "$MARK/h3.done"
    continue
  fi
  if [ ! -f "$MARK/h4a.done" ]; then
    eval_job h4-mde-a configs/eval/s2-mde-a.yaml "$B8" "$HOLD" && touch "$MARK/h4a.done"
    continue
  fi
  if [ ! -f "$MARK/h4b.done" ]; then
    eval_job h4-mde-b configs/eval/s2-mde-b.yaml "$B8" "$HOLD" && touch "$MARK/h4b.done"
    continue
  fi
  if [ ! -f "$MARK/h5.done" ]; then
    log "HOST_H5 write verdict from eval logs; M2 will not start"
    {
      echo "verdict_pending_parse"
      echo "do_not_start_m2"
      echo "see memory/proposals/2026-12-13-auto-host-plan.md"
    } >"$MARK/h5.verdict"
    touch "$MARK/h5.done"
    log "HOST_H5_DONE"
    exit 0
  fi
done
