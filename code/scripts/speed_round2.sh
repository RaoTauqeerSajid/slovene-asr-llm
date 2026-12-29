#!/bin/bash
# Stages of the speed measurement in the second round (slurm/speed2.sbatch). Stages that have a result are skipped, so a second job continues.
# The prompted and fine-tuned models of the main table are listed in work/speed_prompts.txt, one per line: <model> <method>[,<method>].
out=$1; mkdir -p results/$out; o="--out $out"
{ date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; lscpu | grep "Model name"; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
run() { python scripts/speed.py "$@"; }
prompt() { /usr/bin/python3 scripts/speed_vllm.py "$@" || echo "FAILED: $*"; }
S=SlovenianGPT=gordicaleksa/SlovenianGPT=mistralai/Mistral-7B-v0.1; G=GaMS-1B=cjvt/GaMS-1B=cjvt/GaMS-1B
run recogniser $o; run beam $o; run words=all $o
[ -f results/fusion/words.json ] && run fusion=full $o; run fusion=- $o
run llm=$S $o; run llm=$G $o; run chain=$S $o; run tree=$S $o; run tree=$G $o
while read -r model methods; do [ -n "$model" ] && prompt $model $methods $o < /dev/null; done < work/speed_prompts.txt
run salm=$(cat work/speed_salm.txt) $o
run mlm=EMBEDDIA/sloberta $o
for m in Mistral-7B=/paper/models/mistral-7b-v0.1=/paper/models/mistral-7b-v0.1 GaMS-2B=cjvt/GaMS-2B=cjvt/GaMS-2B Gemma-2-2B=/paper/models/gemma-2-2b=/paper/models/gemma-2-2b GaMS-9B=cjvt/GaMS-9B=cjvt/GaMS-9B GaMS3-12B=/paper/models/gams3-12b=/paper/models/gams3-12b \
  GaMS-27B=/paper/models/gams-27b=/paper/models/gams-27b Gemma-2-27B=google/gemma-2-27b=google/gemma-2-27b; do IFS="=" read -r s _ <<< "$m"; [ -f results/rescoring/plain__$s.pkl ] && run llm=$m $o; done
{ date; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
