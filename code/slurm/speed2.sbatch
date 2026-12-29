#!/bin/bash
#SBATCH --job-name=csl-speed2
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=02:15:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Speed measurement of the second round on the same node as the first; the stages are in scripts/speed_round2.sh. Usage: speed2.sbatch <folder in results/>
source $PAPER/slurm/env.sh
"${RUN[@]}" bash scripts/speed_round2.sh "$1"
