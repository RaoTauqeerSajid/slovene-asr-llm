#!/bin/bash
# Stages of the speed measurement in the third round (slurm/speed3.sbatch). All stages of a folder come from one job on one computer, and every LLM gets the lists that
# the timed search of the same job has produced. Stages that have a result are skipped, so a second job can continue.
# Usage: speed_round3.sh <folder in results/> main|all        main: the systems of the main table (measured twice, in two jobs); all: also the other language models
# The prompted and fine-tuned models of the main table stand in work/speed_prompts.txt, one per line: <model> <method>[,<method>].
out=$1; mkdir -p results/$out; o="--out $out ${LIMIT:+--limit $LIMIT}"  # LIMIT=5: a quick test with 5 utterances per test set
{ date; hostname; nvidia-smi --query-gpu=name --format=csv,noheader; lscpu | grep "Model name"; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
run() { python scripts/speed.py "$@"; }
prompt() { /usr/bin/python3 scripts/speed_vllm.py "$@" || echo "FAILED: $*"; }
S=SlovenianGPT=gordicaleksa/SlovenianGPT=mistralai/Mistral-7B-v0.1; G=GaMS-1B=cjvt/GaMS-1B=cjvt/GaMS-1B
run recogniser $o; run beam $o; run fusion=- $o; run fusion=full $o; run words=all $o
run llm=$S $o; run llm=$G $o; run chain=$S $o; run chain=$S=fusion $o; run tree=$S $o; run tree=$G $o
while read -r model methods; do [ -n "$model" ] && prompt $model $methods $o < /dev/null; done < work/speed_prompts.txt
run salm=$(cat work/speed_salm.txt) $o
run mlm=EMBEDDIA/sloberta $o
if [ "$2" = all ]; then
  P=/paper/models
  for m in GaMS-9B=cjvt/GaMS-9B=cjvt/GaMS-9B EuroLLM-9B=utter-project/EuroLLM-9B=utter-project/EuroLLM-9B OPT-1.3B=$P/opt-1.3b=$P/opt-1.3b Mistral-7B=$P/mistral-7b-v0.1=$P/mistral-7b-v0.1 GaMS-2B=cjvt/GaMS-2B=cjvt/GaMS-2B \
    Gemma-2-2B=$P/gemma-2-2b=$P/gemma-2-2b Llama-3.1-8B=meta-llama/Llama-3.1-8B=meta-llama/Llama-3.1-8B Gemma-2-9B=google/gemma-2-9b=google/gemma-2-9b GaMS3-12B=$P/gams3-12b=$P/gams3-12b Gemma-3-12B=google/gemma-3-12b-pt=google/gemma-3-12b-pt \
    GaMS-27B=$P/gams-27b=$P/gams-27b Gemma-2-27B=google/gemma-2-27b=google/gemma-2-27b Gemma-3-27B=google/gemma-3-27b-pt=google/gemma-3-27b-pt; do run llm=$m $o; done
fi
{ date; echo "load of the node: $(cut -d" " -f1-3 /proc/loadavg)"; } | tee -a results/$out/machine.txt
