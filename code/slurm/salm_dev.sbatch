#!/bin/bash
#SBATCH --job-name=csl-salm
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:45:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
"${RUN[@]}" python scripts/salm_dev.py "$1"
