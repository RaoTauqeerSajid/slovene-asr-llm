#!/bin/bash
#SBATCH --job-name=csl-order-find
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=none
#SBATCH --cpus-per-task=32
#SBATCH --mem=90G
#SBATCH --time=02:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Beam search with the word model of another order, weights chosen as for the 4-gram models. Usage: order_find.sbatch <order>
set -euo pipefail; cd $PAPER; o=$1; hostname; date
export PYTHONPATH=$PWD/.venv/lib/python3.10/site-packages OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cp models/words_10pct_o$o.binary "$SCRATCH/m.binary"; time python3 scripts/word_fusion.py "$SCRATCH/m.binary" words_10pct_o$o $SLURM_CPUS_PER_TASK; rm "$SCRATCH/m.binary"
(cd scripts && python3 fusion_wer.py words_10pct_o$o && python3 fusion_errors.py words_10pct_o$o); date
