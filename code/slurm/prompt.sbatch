#!/bin/bash
#SBATCH --job-name=csl-prompt
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=01:45:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Usage: sbatch prompt.sbatch "<model> <methods> [options]" ["<model> <methods> [options]" ...]
source $PAPER/slurm/env.sh
# vLLM is installed for the image's system Python, not for the NeMo environment.
"${RUN[@]}" bash -c 'for item in "$@"; do /usr/bin/python3 scripts/prompt_vllm.py $item || echo "FAILED: $item"; done' _ "$@"
