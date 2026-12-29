#!/bin/bash
#SBATCH --job-name=csl-cpu
#SBATCH --account=<account>
#SBATCH --partition=amd
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Any calculation without a GPU, so that nothing runs on the login node.
# Usage: sbatch slurm/cpu.sbatch '<command>'      (runs in csl-paper/)
set -euo pipefail
cd $PAPER
export PYTHONPATH=$PWD/.venv/lib/python3.10/site-packages   # the .venv does not start on every node
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname; date; echo "$1"
bash -euo pipefail -c "$1"
date
