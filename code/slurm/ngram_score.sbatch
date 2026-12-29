#!/bin/bash
#SBATCH --job-name=csl-ngscore
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --nodelist=ixb4
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Usage: sbatch ngram_score.sbatch <name> ...      models/words_<name>.binary -> scores/Words-<name>.npy
source $PAPER/slurm/env.sh
no_gpu
"${RUN[@]}" bash -c 'for n in "$@"; do python scripts/ngram_score.py models/words_$n.binary work/texts.parquet scores/Words-$n.npy || exit 1; done
[ -f work/canary_texts.parquet ] && python scripts/ngram_score.py models/words_$1.binary work/canary_texts.parquet scores/canary/Words-$1.npy' _ "$@"
