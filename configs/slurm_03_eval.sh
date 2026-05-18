#!/bin/bash
#SBATCH --job-name=sqaVL_eval
#SBATCH --account=grp_cbaral
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/eval_%j.out
#SBATCH --error=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/eval_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

set -euo pipefail

SCRATCH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export WANDB_PROJECT=scienceqa-multimodal-agent
export CUDA_VISIBLE_DEVICES=0

ADAPTER_PATH=${ADAPTER_PATH:-"$SCRATCH/outputs/best_checkpoint"}

echo "[$(date)] Running evaluation..."
python scripts/eval.py \
    --model_config configs/model_config.yaml \
    --eval_config configs/eval_config.yaml \
    --adapter_path $ADAPTER_PATH \
    --data_dir $SCRATCH/data \
    --output_dir $SCRATCH/eval_results

echo "[$(date)] Evaluation complete."
