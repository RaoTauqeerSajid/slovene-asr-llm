#!/bin/bash
#SBATCH --job-name=csl-logprobs
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=gpu:L4:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
"${RUN[@]}" python scripts/logprobs.py
