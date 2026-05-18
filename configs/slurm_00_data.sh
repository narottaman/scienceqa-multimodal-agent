#!/bin/bash
#SBATCH --job-name=sqaVL_data
#SBATCH --account=grp_cbaral
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/data_%j.out
#SBATCH --error=/scratch/ngangada/portfolio/scienceqa-multimodal-agent/logs/data_%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=ngangada@asu.edu

set -euo pipefail

SCRATCH=/scratch/ngangada/portfolio/scienceqa-multimodal-agent
mkdir -p $SCRATCH/logs $SCRATCH/data

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ~/envs/gsm8k_agent

export HF_HOME=/scratch/ngangada/hf_cache
export TRANSFORMERS_CACHE=/scratch/ngangada/hf_cache
export HF_DATASETS_CACHE=/scratch/ngangada/hf_cache

echo "[$(date)] Starting data download and preprocessing..."
python scripts/load_data.py \
    --output_dir $SCRATCH/data \
    --hf_cache_dir /scratch/ngangada/hf_cache

echo "[$(date)] Running dataset inspection..."
python scripts/inspect_dataset.py \
    --data_dir $SCRATCH/data

echo "[$(date)] Data pipeline complete."
