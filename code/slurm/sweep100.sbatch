#!/bin/bash
#SBATCH --job-name=csl-sweep100
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --nodelist=ixb4
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# The plain lists once more with the early stop of the decoder, and the search for the 4-gram weights with the beam width of the experiments.
source $PAPER/slurm/env.sh
no_gpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${RUN[@]}" bash -c '
set -e
LM=/paper/models/artur_4gram_events.binary
python scripts/beam_decode.py lists --name plain_stop --widths 100 --lm $LM --alpha 0 --beta 0
python scripts/beam_decode.py sweep --lm $LM --width 100 --merged --tag _merged --alphas=0.25,0.5,0.75,1,1.25,1.5,1.75,2,2.5,3 --betas=-1,0,0.5,1,1.5,2,2.5,3,4'
