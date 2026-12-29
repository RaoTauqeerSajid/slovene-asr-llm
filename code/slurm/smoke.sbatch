#!/bin/bash
#SBATCH --job-name=csl-smoke
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=gpu:L4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c '
set -e
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
python -c "import torch,transformers,flash_attn; print(torch.__version__, transformers.__version__, flash_attn.__version__)"
python scripts/smoke_test.py thesis
S="gordicaleksa/SlovenianGPT mistralai/Mistral-7B-v0.1 results/smoke/texts.parquet"
python scripts/llm_score.py $S results/smoke/mine_bf16.npy --bf16-logsoftmax --budget 8192
python scripts/llm_score.py $S results/smoke/mine_fp32.npy --budget 8192
python scripts/smoke_test.py compare'
