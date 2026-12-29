#!/bin/bash
#SBATCH --job-name=csl-ngfull
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --nodelist=apl
#SBATCH --gres=none
#SBATCH --cpus-per-task=12
#SBATCH --mem=165G
#SBATCH --time=11:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# The word 4-gram model from the whole text collection (as ngram.sbatch all 1 220G --prune 0 0 1 1 --vocab_estimate 60000000), but with all its words,
# for use during the beam search. The filtered text is searched once more for test sentences on its way to lmplz (scripts/rescan.cpp).
# Writes models/words_full.binary (trie, not quantised) and results/overlap/rescan{.txt,_references.tsv}
set -euo pipefail
cd $PAPER
T=$SCRATCH; C="$TEXT_COLLECTION"
mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort)
hostname; df -h "$T" | tail -1; date
mkfifo "$T/text" "$T/copy"
./tools/rescan work/refs.tsv results/overlap/rescan 4 < "$T/copy" &
./tools/ngram_text work/refs.tsv 6 1 "$C"/slovene_corpora/*.jsonl work/wikipedia_sl.jsonl "$C/omf.jsonl" "${NUK[@]}" 2> logs/ngram_text_full.log | tee "$T/copy" > "$T/text" &
time ./tools/bin/lmplz -o 4 -S 125G -T "$T/" --discount_fallback --prune 0 0 1 1 --vocab_estimate 60000000 < "$T/text" > "$T/full.arpa"
wait; tail -1 logs/ngram_text_full.log; ls -la "$T/full.arpa"; head -7 "$T/full.arpa"; date
time ./tools/bin/build_binary -T "$T/" -S 100G trie "$T/full.arpa" "$T/words_full.binary"
cp "$T/words_full.binary" models/words_full.part && mv models/words_full.part models/words_full.binary; ls -la models/words_full.binary; date
