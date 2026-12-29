#!/bin/bash
# Chooses all weights on the development set again: two weights for every scorer (tune.py), three for every LLM together with the word 4-gram model (combine.py).
# About 15 minutes with four processes. Logs in work/logs2/weights_*.txt. Usage: scripts/weights.sh [two|three]
cd "$(dirname "$0")/.." || exit 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=.venv/bin/python; LLMS="GaMS-1B GaMS-2B SlovenianGPT GaMS-9B GaMS3-12B GaMS-27B OPT-1.3B Gemma-2-2B Mistral-7B Llama-3.1-8B EuroLLM-9B Gemma-2-9B Gemma-3-12B Gemma-2-27B Gemma-3-27B Llama-3.1-70B"
if [ "$1" != three ]; then
  $P scripts/tune.py plain "$(echo $LLMS SloBERTa Words-artur Words-1pct Words-10pct Words-all | tr ' ' ,)" > work/logs2/weights_plain.txt 2>&1 || echo "tune plain FAILED"
  $P scripts/tune.py 4gram GaMS-1B,SlovenianGPT,GaMS-9B,Llama-3.1-8B,EuroLLM-9B,Gemma-2-9B,Gemma-3-12B,Gemma-3-27B,SloBERTa > work/logs2/weights_4gram.txt 2>&1 || echo "tune 4gram FAILED"
fi
if [ "$1" != two ]; then
  : > work/logs2/weights_three.txt
  for m in $LLMS SloBERTa; do $P scripts/combine.py $m Words-all >> work/logs2/weights_three.txt 2>&1 || echo "combine $m FAILED"; done
  for m in $LLMS; do [ -f scores/words/$m.npy ] && { $P scripts/combine.py $m Words-all words >> work/logs2/weights_three.txt 2>&1 || echo "combine $m words FAILED"; }; done
fi
