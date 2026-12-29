#!/bin/bash
#SBATCH --job-name=csl-r4-ngscore
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=00:40:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Scores of the word 4-gram model for the lists of ROG-dialog with the COMPLETE model. The smaller file words_all.binary holds only the words of the older hypotheses and gave wrong scores here.
source $PAPER/work/round4/rogroot/env.sh
no_gpu
"${RUN[@]}" bash -c 'python scripts/ngram_score.py models/words_full.binary work/texts.parquet scores/Words-all.npy && python scripts/words_scores.py words'
