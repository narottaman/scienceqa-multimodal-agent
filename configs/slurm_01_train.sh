#!/bin/bash
#SBATCH --job-name=sqaVL_sft
#SBATCH --account=grp_cbaral
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/train_%j.out
#SBATCH --error=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/train_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

set -euo pipefail

SCRATCH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent
mkdir -p $SCRATCH/logs $SCRATCH/outputs

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export TRANSFORMERS_CACHE=/scratch/ngangada/hf_cache
export WANDB_PROJECT=scienceqa-multimodal-agent
export TOKENIZERS_PARALLELISM=false

# A100-specific optimizations
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0

echo "[$(date)] GPU info:"
nvidia-smi

echo "[$(date)] Starting SFT training..."
python scripts/train_sft.py \
    --model_config configs/model_config.yaml \
    --sft_config configs/sft_config.yaml \
    --data_dir $SCRATCH/data \
    --output_dir $SCRATCH/outputs/sft_$(date +%Y%m%d_%H%M%S)

echo "[$(date)] Training complete."
