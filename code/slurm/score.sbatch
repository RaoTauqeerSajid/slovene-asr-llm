#!/bin/bash
#SBATCH --job-name=csl-score
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=01:45:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# START=N scores only the texts from N on, so that two jobs can share a model (scripts/score_blocks.py).
# CHUNK is the number of tokens whose probabilities are calculated at once; smaller values need less GPU memory and give the same scores.
# The texts of the plain lists come first (0 to 5,028,985), those that occur only in the lists of the 4-gram fusion follow.
# Usage: sbatch score.sbatch <short name>=<model>=<tokenizer> ...      scores work/texts.parquet with each model in turn
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c '
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
for item in "$@"; do
  IFS="=" read -r short model tokenizer <<< "$item"
  if [ "$short" = SloBERTa ]; then python scripts/masked_score.py "$model" work/texts.parquet scores/$short.npy
  else python scripts/llm_score.py "$model" "$tokenizer" work/texts.parquet scores/$short.npy --budget ${BUDGET:-49152} --head-chunk ${CHUNK:-8192} --start ${START:-0} ${STOP:+--stop $STOP}; fi || exit 1
done' _ "$@"
