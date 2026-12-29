#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --output=$PAPER/logs/%x-%j.log
#SBATCH --job-name=csl-r4-rog3
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=01:30:00
source $PAPER/work/round4/rogroot/env.sh
"${RUN[@]}" bash -c '
run() { /usr/bin/python3 scripts/prompt_vllm.py "$@" --sets ROG --n 10 || echo "FAILED $*"; }
for m in aklemen/sloveniangpt-whisper-ctc-h2t-128-64 aklemen/sloveniangpt-ctc-h2t-128-64 aklemen/gams-9b-whisper-ctc-h2t /paper/models/step3000/gams-9b-ctc-h2t-128-64; do for l in plain words; do run $m h2t --lists $l --out /paper/results/prompting_$l; done; done
run /paper/models/GaMS3-12B-Instruct zero-shot-gec+en+scores --out /paper/results/prompting_plain
run cjvt/GaMS-9B-Instruct selection+en+scores --out /paper/results/prompting_plain'
