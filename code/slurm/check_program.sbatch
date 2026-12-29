#!/bin/bash
#SBATCH --job-name=csl-r3-check
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=none
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Our search program against the OpenSeq2Seq decoder on all sets (scripts/check_program.py)
cd $PAPER
python3 scripts/check_program.py run $SLURM_CPUS_PER_TASK
