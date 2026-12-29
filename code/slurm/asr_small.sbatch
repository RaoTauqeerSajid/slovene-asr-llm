#!/bin/bash
#SBATCH --job-name=csl-asr
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=gpu:L4:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Usage: sbatch asr_small.sbatch "<model> [options]" ["<model> [options]" ...]
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'for item in "$@"; do python scripts/asr_baselines.py $item || exit 1; done' _ "$@"
