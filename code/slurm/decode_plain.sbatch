#!/bin/bash
#SBATCH --job-name=csl-decode
#SBATCH --account=<account>
#SBATCH --partition=amd
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
no_gpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${RUN[@]}" python scripts/beam_decode.py lists --name plain --widths 100
