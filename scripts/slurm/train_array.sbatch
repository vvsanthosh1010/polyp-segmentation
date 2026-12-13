#!/bin/bash
# One Slurm array task = one training run of a grid shard.
#
# Submit from the repository root on an Explorer login node, e.g. for shard 0/2:
#   mkdir -p logs/slurm      # Slurm does not create the --output folder
#   N=$(python scripts/run_grid.py --count --shard 0/2)
#   sbatch --array=0-$((N-1))%4 --export=ALL,SHARD=0/2 scripts/slurm/train_array.sbatch
# %4 = at most 4 tasks (GPUs) at once, the per-user limit on the `gpu` partition.
# Finished runs exit immediately (DONE), so resubmitting the same command
# after failures or time-outs only redoes what is missing; partial runs resume.
#
#SBATCH --job-name=polyp-grid
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source .venv/bin/activate
: "${SHARD:?set SHARD, e.g. --export=ALL,SHARD=0/2}"
echo "host $(hostname)  shard ${SHARD}  task ${SLURM_ARRAY_TASK_ID}  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python scripts/run_grid.py --machine explorer --shard "${SHARD}" --index "${SLURM_ARRAY_TASK_ID}"
