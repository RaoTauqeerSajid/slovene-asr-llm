#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --output=$PAPER/logs/%x-%j.log
#SBATCH --job-name=csl-r4-rog4
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
source $PAPER/work/round4/rogroot/env.sh
"${RUN[@]}" python scripts/salm_test.py conformer-ctc-sloveniangpt
