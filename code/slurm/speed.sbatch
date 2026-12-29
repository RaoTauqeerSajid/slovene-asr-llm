#!/bin/bash
#SBATCH --job-name=csl-speed
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_BRD:H100
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:15:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# All stages of the speed measurement on one GPU; stages that have a result are skipped. Usage: speed.sbatch <folder in results/> [--limit N]
source $PAPER/slurm/env.sh
"${RUN[@]}" bash -c '
out=$1; shift; mkdir -p results/$out
{ date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; lscpu | grep "Model name"; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
run() { python scripts/speed.py "$@"; }
prompt() { /usr/bin/python3 scripts/speed_vllm.py "$@" || echo "FAILED: $*"; }
o="--out $out"
run recogniser $o "$@"; run beam $o "$@"
for m in SlovenianGPT=gordicaleksa/SlovenianGPT=mistralai/Mistral-7B-v0.1 GaMS-1B=cjvt/GaMS-1B=cjvt/GaMS-1B; do run llm=$m $o "$@"; done
[ -f models/words_all.binary ] && run words=all $o "$@"
run mlm=EMBEDDIA/sloberta $o "$@"
prompt google/gemma-3-12b-it task-activating-gec,selection $o "$@"
prompt aklemen/gams-9b-whisper-ctc-h2t h2t $o "$@"
run salm=conformer-gams-9b-adapter-d2048 $o "$@"
for m in GaMS-9B=cjvt/GaMS-9B=cjvt/GaMS-9B Gemma-2-9B=google/gemma-2-9b=google/gemma-2-9b EuroLLM-9B=utter-project/EuroLLM-9B=utter-project/EuroLLM-9B \
  Llama-3.1-8B=meta-llama/Llama-3.1-8B=meta-llama/Llama-3.1-8B Gemma-3-12B=google/gemma-3-12b-pt=google/gemma-3-12b-pt Gemma-3-27B=google/gemma-3-27b-pt=google/gemma-3-27b-pt; do run llm=$m $o "$@"; done
for m in OPT-1.3B=/paper/models/opt-1.3b=/paper/models/opt-1.3b Mistral-7B=/paper/models/mistral-7b-v0.1=/paper/models/mistral-7b-v0.1; do run llm=$m $o "$@"; done
{ date; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
' _ "$@"
