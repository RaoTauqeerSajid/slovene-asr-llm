#!/bin/bash
#SBATCH --job-name=csl-ngram
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --nodelist=ixb4
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Word 4-gram model from the Slovene text collection without test and development sentences (scripts/ngram_text.cpp).
# Usage: sbatch [--mem=..] ngram.sbatch <name> <share of the documents> <sorting memory> [lmplz options]      writes models/words_<name>.binary
set -euo pipefail
cd $PAPER
name=$1 share=$2 memory=$3; shift 3
T=$SCRATCH  # fast local disk of the node, emptied by Slurm after the job
C="$TEXT_COLLECTION"
if [ "$name" = artur ]; then sed -E 's/<[a-z]+>/ /g; s/ +/ /g; s/^ //; s/ $//' <(python3 -c '
import json
for l in open("../../datasets/artur/v1.0/nemo/train.nemo", encoding="utf-8"): print(json.loads(l)["text"])') | grep -v '^$' > "$T/text"
else
  mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort)
  mkfifo "$T/text"
  ./tools/ngram_text work/refs.tsv 8 "$share" "$C"/slovene_corpora/*.jsonl work/wikipedia_sl.jsonl "$C/omf.jsonl" "${NUK[@]}" > "$T/text" 2> logs/ngram_text_$name.log &
fi
date; time ./tools/bin/lmplz -o 4 -S "$memory" -T "$T/" --discount_fallback "$@" < "$T/text" > "$T/full.arpa"
wait; tail -1 logs/ngram_text_$name.log 2>/dev/null || true
date; ls -la "$T/full.arpa"; ./tools/arpa_filter work/ngram_words.txt "$T" < "$T/full.arpa" > "$T/small.arpa"
date; ./tools/bin/build_binary -T "$T/" -S 40G trie "$T/small.arpa" models/words_$name.binary
ls -la models/words_$name.binary; date
