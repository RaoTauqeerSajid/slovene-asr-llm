#!/bin/bash
#SBATCH --job-name=csl-salm
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:15:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Usage: sbatch salm_test.sbatch <variant>      test sets, then the long recordings in pieces (scripts/salm_test.py, scripts/cut_long.py)
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'python scripts/salm_test.py "$1" --pieces && python scripts/salm_test.py "$1"' _ "$1"
