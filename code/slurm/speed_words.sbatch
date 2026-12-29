#!/bin/bash
#SBATCH --job-name=csl-speedw
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --nodelist=ixh
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Speed of rescoring with the word n-gram model, on the same computer as the other stages. Usage: speed_words.sbatch <folder> [<folder> ...]
source $PAPER/slurm/env.sh
no_gpu
"${RUN[@]}" bash -c 'for f in "$@"; do python scripts/speed.py words=all --out $f; done' _ "$@"
