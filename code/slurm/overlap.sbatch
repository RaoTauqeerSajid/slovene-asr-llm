#!/bin/bash
#SBATCH --job-name=csl-overlap
#SBATCH --account=<account>
#SBATCH --partition=amd
#SBATCH --cpus-per-task=48
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
cd $PAPER
C="$TEXT_COLLECTION"
mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort)
time ./tools/overlap work/refs.tsv 48 results/overlap/overlap.tsv "$C"/slovene_corpora/*.jsonl work/wikipedia_sl.jsonl "$C/omf.jsonl" "${NUK[@]}"
