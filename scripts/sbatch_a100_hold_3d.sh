#!/bin/bash
#SBATCH -J a100-hold
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:NVIDIAA100-PCIE-40GB:4
#SBATCH -c 24
#SBATCH --mem=60G
#SBATCH -t 3-00:00:00
#SBATCH -o /public/home/tangzili/WAFT-Stereo/logs/a100-hold-%j.out
#SBATCH -e /public/home/tangzili/WAFT-Stereo/logs/a100-hold-%j.err

# 同一节点 4×A100，占满 3 天。训练用 srun --jobid=$SLURM_JOB_ID 进这个分配。
set -euo pipefail
cd /public/home/tangzili/WAFT-Stereo
echo "host=$(hostname) date=$(date) job=$SLURM_JOB_ID"
nvidia-smi -L || true
mkdir -p logs
echo "$SLURM_JOB_ID $(hostname) $(date)" > logs/a100_hold_job.txt
while true; do
  date
  nvidia-smi -L || true
  sleep 300
done
