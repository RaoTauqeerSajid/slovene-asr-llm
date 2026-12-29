#!/bin/bash
#SBATCH --job-name=csl-build
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
unset PYTHONPATH
"${RUN[@]}" --container-remap-root --container-writable bash scripts/build_tools.sh
