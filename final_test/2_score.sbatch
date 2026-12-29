#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --output=$PAPER/logs/%x-%j.log
#SBATCH --job-name=csl-r4-rog2
#SBATCH --cpus-per-task=10
#SBATCH --mem=100G
#SBATCH --time=02:00:00
source $PAPER/work/round4/rogroot/env.sh
"${RUN[@]}" bash -c '
n=$(cat work/plain_texts.txt)
for item in "$@"; do IFS="=" read -r short model tokenizer <<< "$item"; stop="--stop $n"; [ "$short" = SlovenianGPT ] && stop=""
  if [ "$short" = SloBERTa ]; then python scripts/masked_score.py "$model" work/texts.parquet scores/$short.npy
  else python scripts/llm_score.py "$model" "$tokenizer" work/texts.parquet scores/$short.npy --budget 49152 --head-chunk 8192 $stop; fi || echo "FAILED $short"
done' _ "$@"
