#!/bin/bash
#SBATCH --job-name=csl-trie
#SBATCH --account=<account>
#SBATCH --partition=dev,frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=4
#SBATCH --mem=90G
#SBATCH --time=02:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# LLM scores for whole lists (scripts/trie_score.py). Several copies of this job can work on the same model. Usage: sbatch trie.sbatch "<llm> <tokenizer> <lists> <name> [options]" ...
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'for item in "$@"; do python scripts/trie_score.py $item || exit 1; done' _ "$@"
