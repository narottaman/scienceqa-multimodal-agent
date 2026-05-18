#!/bin/bash
#SBATCH --job-name=sqaVL_agent
#SBATCH --account=grp_cbaral
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/agent_%j.out
#SBATCH --error=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/agent_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

set -euo pipefail

SCRATCH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export WANDB_PROJECT=scienceqa-multimodal-agent
export CUDA_VISIBLE_DEVICES=0

# Pass adapter path via env or arg
ADAPTER_PATH=${ADAPTER_PATH:-"$SCRATCH/outputs/best_checkpoint"}

echo "[$(date)] Running agent on test split..."
python scripts/run_agent.py \
    --model_config configs/model_config.yaml \
    --agent_config configs/agent_config.yaml \
    --adapter_path $ADAPTER_PATH \
    --data_dir $SCRATCH/data \
    --split test \
    --output_dir $SCRATCH/agent_outputs

echo "[$(date)] Agent run complete."
