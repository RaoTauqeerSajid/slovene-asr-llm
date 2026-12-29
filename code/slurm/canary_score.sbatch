#!/bin/bash
#SBATCH --job-name=csl-canscore
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:55:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# LLM scores for the hypotheses of the second recogniser. Usage: sbatch canary_score.sbatch <short>=<model>=<tokenizer> ...
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'mkdir -p scores/canary; for x in "$@"; do IFS="=" read -r s m t <<< "$x"; python scripts/llm_score.py $m $t work/canary_texts.parquet scores/canary/$s.npy --budget ${BUDGET:-49152} || exit 1; done' _ "$@"
