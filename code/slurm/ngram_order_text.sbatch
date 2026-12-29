#!/bin/bash
#SBATCH --job-name=csl-order-text
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# The 10% sample of the text collection without test sentences, exactly as for the 4-gram model from this sample (ngram_vocab.sbatch 10pct=0.1)
set -euo pipefail; cd $PAPER; hostname; date
C="$TEXT_COLLECTION"; mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort)
./tools/ngram_text work/refs.tsv 6 0.1 "$C"/slovene_corpora/*.jsonl work/wikipedia_sl.jsonl "$C/omf.jsonl" "${NUK[@]}" > work/round13/text_10pct.part 2> logs/ngram_text_10pct_order.log
mv work/round13/text_10pct.part work/round13/text_10pct.txt; ls -la work/round13/text_10pct.txt; tail -1 logs/ngram_text_10pct_order.log; tail -1 logs/ngram_text_10pct_full.log; date
