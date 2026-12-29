#!/bin/bash
#SBATCH --job-name=csl-canary
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --time=05:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Usage: sbatch canary.sbatch "<options of canary_nbest.py>" ["<options>" ...]
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'for item in "$@"; do python scripts/canary_nbest.py $item || exit 1; done' _ "$@"
