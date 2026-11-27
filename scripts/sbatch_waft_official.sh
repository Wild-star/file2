#!/usr/bin/env bash
#SBATCH -J waft-official
#SBATCH -p batch
#SBATCH --gres=gpu:TeslaV100-SXM2-32GB:2
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH -o logs/waft-official-%j.out
#SBATCH -e logs/waft-official-%j.err

set -euo pipefail

ROOT="/public/home/tangzili/WAFT-Stereo"
cd "$ROOT"

source /public/home/tangzili/conda3/etc/profile.d/conda.sh
conda activate waft-stereo-xf

export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "host=$(hostname) date=$(date)"
nvidia-smi -L

CKPT="ckpts/official/SynLarge/DAv2S-4.pth"
if [ ! -s "$CKPT" ]; then
  echo "missing official checkpoint: $CKPT" >&2
  exit 1
fi

if [ "${SKIP_EVAL:-0}" != "1" ]; then
  echo "===== official inference: KITTI 2015 ====="
  CUDA_VISIBLE_DEVICES=0 python main.py --num-gpus 1 --eval-only \
    --config-file configs/eval/kitti2015_S.yaml \
    --ckpt "$CKPT"

  echo "===== official inference: ETH3D ====="
  CUDA_VISIBLE_DEVICES=0 python main.py --num-gpus 1 --eval-only \
    --config-file configs/eval/eth3d_S.yaml \
    --ckpt "$CKPT"
fi

echo "===== official training: DAv2S-4 repro ====="
# 计算能力 8.0 以下没有 bf16，改用 fp32。
MP="$(python - <<'PY'
import torch
major, _ = torch.cuda.get_device_capability()
print("True" if major >= 8 else "False")
PY
)"
echo "SOLVER.MIX_PRECISION=$MP"
python main.py --num-gpus 2 --config-file configs/SynLarge/DAv2S-4-repro.yaml --seed 42 \
  SOLVER.MIX_PRECISION "$MP"
