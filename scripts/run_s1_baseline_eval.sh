#!/bin/bash
# S1：official / v12 / R1 / R2 在 KITTI12/15、ETH3D、Middlebury F/H/Q 上评细指标。
# WMGStereo 本地没有，本脚本不评。禁止 GT<192。
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs runs/eval/s1

HOLD="${1:-}"
if [ -z "$HOLD" ]; then
  HOLD="$(squeue -u tangzili -h -o '%i %j %t' | awk '$2=="a100-hold" && $3=="R"{print $1; exit}')"
fi
if [ -z "${HOLD:-}" ]; then
  echo "S1_FAIL no running a100-hold" >&2
  exit 1
fi

OUT="$ROOT/logs/waft-s1-eval.out"
ERR="$ROOT/logs/waft-s1-eval.err"
: >"$OUT"
: >"$ERR"
echo "S1_BEGIN hold=$HOLD $(date)" | tee -a "$OUT"

eval_one() {
  local name="$1"
  local ckpt="$2"
  echo "S1_CKPT $name $ckpt $(date)" | tee -a "$OUT"
  if [ ! -f "$ckpt" ]; then
    echo "S1_SKIP missing $ckpt" | tee -a "$OUT"
    return 0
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
      echo host=\$(hostname) date=\$(date) name=$name
      python main.py --num-gpus 4 --eval-only --config-file configs/eval/s1-baseline.yaml \
        --ckpt $ckpt --seed 42 CUDNN_BENCHMARK False DATALOADER.NUM_WORKERS 2
    " >>"$OUT" 2>>"$ERR"
  echo "S1_CKPT_DONE $name exit=$? $(date)" | tee -a "$OUT"
}

eval_one official ckpts/official/SynLarge/DAv2S-4.pth
eval_one v12_40k ckpts/SynLarge/DAv2S-4-ctrl-v12/42/step_040000.pth
eval_one r1_20k ckpts/SynLarge/DAv2S-4-cover-r1/42/step_020000.pth
eval_one r1_40k ckpts/SynLarge/DAv2S-4-cover-r1/42/step_040000.pth
eval_one r2_10k ckpts/SynLarge/DAv2S-4-distill-r2/42/step_010000.pth
eval_one r2_40k ckpts/SynLarge/DAv2S-4-distill-r2/42/step_040000.pth

echo "S1_TRAIN_DONE $(date)" | tee -a "$OUT"
echo "S1_NOTE WMGStereo missing; v12 10k/20k/30k missing" | tee -a "$OUT"
