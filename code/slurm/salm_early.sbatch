#!/bin/bash
#SBATCH --job-name=csl-b3-speech
#SBATCH --account=<account>
#SBATCH --partition=dev,frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --cpus-per-task=6
#SBATCH --mem=70G
#SBATCH --time=02:45:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# The two early speech models with the instruction of their training: development set, then test sets and pieces for the one with SlovenianGPT
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c 'set -e; python scripts/salm_dev.py conformer-ctc-sloveniangpt; python scripts/salm_dev.py conformer-ctc-gams-9b; python scripts/salm_test.py conformer-ctc-sloveniangpt; python scripts/salm_test.py conformer-ctc-sloveniangpt --pieces'
