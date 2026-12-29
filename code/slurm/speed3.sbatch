#!/bin/bash
#SBATCH --job-name=csl-speed3
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=02:15:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Speed measurement of the third round; the stages are in scripts/speed_round3.sh. Usage: speed3.sbatch <folder in results/> main|all
source $PAPER/slurm/env.sh
"${RUN[@]}" bash scripts/speed_round3.sh "$1" "$2"
