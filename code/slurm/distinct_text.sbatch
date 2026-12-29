#!/bin/bash
#SBATCH --job-name=csl-distinct
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=00:20:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# How much of the Slovene text collection is distinct (scripts/distinct_text.cpp). Writes results/overlap/distinct_text.csv
cd $PAPER
C="$TEXT_COLLECTION"; S="$C/slovene_corpora"
mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort); P=("Periodicals=$C/omf.jsonl"); for f in "${NUK[@]}"; do P+=("Periodicals=$f"); done
time ./tools/distinct_text 32 "metaFida=$S/metafida_exact_dedup.jsonl" "mC4=$S/mc4_sl_fdedup.jsonl" "CLASSLA-web=$S/CLASSLA-web-2024_sl_fdedup.jsonl" "MaCoCu=$S/macocu_sl_fdedup.jsonl" "KAS=$S/kas_gr_math.jsonl" \
  "CC-100=$S/cc_100_sl_fdedup.jsonl" "Wikipedia=work/wikipedia_sl.jsonl" "${P[@]}" > results/overlap/distinct_text.csv
cat results/overlap/distinct_text.csv
