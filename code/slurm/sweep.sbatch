#!/bin/bash
#SBATCH --job-name=csl-sweep
#SBATCH --account=<account>
#SBATCH --partition=amd
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
source $PAPER/slurm/env.sh
no_gpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${RUN[@]}" bash -c '
set -e
A=0.25,0.5,0.75,1,1.25,1.5,1.75,2,2.5,3; B=-1,0,0.5,1,1.5,2,2.5,3,4
python scripts/beam_decode.py sweep --lm /paper/models/artur_4gram_events.binary --width 10 --alphas=$A --betas=$B
python scripts/beam_decode.py sweep --lm /home_ro/models/n-gram/artur_train_kenlm_4_gram.binary --width 10 --alphas=$A --betas=$B'
