#!/bin/bash
#SBATCH --job-name=csl-r3-mem
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=none
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Largest amount of main memory of the search with a word 4-gram model (three utterances are enough: the model needs almost all of it). Writes results/tables/ngram_memory.json
cd $PAPER
python3 - <<'P'
import json, resource, subprocess
out = {}
for m, w in (("words_10pct_full", "0.48:0.28"), ("words_full", "0.6:0.16")):
    p = subprocess.Popen(["tools/word_beam", "work/pieces.txt", "logprobs/Sofes.npy", "logprobs/Sofes.offsets.npy", f"models/{m}.binary", "100", "1", w, "/dev/null", "unk=23.025851", "first=3"])
    _, _, usage = __import__("os").wait4(p.pid, 0); out[m] = usage.ru_maxrss * 1024 / 1e9
json.dump(out, open("results/tables/ngram_memory.json", "w")); print(out)
P
