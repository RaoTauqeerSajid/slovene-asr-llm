#!/bin/bash
#SBATCH --job-name=csl-fusion
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=none
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Beam search with a word 4-gram model (scripts/word_fusion.py). EXTRA=--no-penalty leaves the penalty for unknown words out. Usage: sbatch word_fusion.sbatch <model>=<name of the lists> ...
set -euo pipefail
cd $PAPER
hostname; date
for item in "$@"; do cp models/${item%%=*}.binary "$SCRATCH/m.binary"; time python3 scripts/word_fusion.py "$SCRATCH/m.binary" ${item##*=} $SLURM_CPUS_PER_TASK ${EXTRA:-}; rm "$SCRATCH/m.binary"; date; done
