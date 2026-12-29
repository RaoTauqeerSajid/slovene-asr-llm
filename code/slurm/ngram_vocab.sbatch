#!/bin/bash
#SBATCH --job-name=csl-ngvocab
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=none
#SBATCH --cpus-per-task=6
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# The smaller word 4-gram models once more, with the same text and options as in ngram.sbatch but with all their words, for use during the beam search.
# Usage: sbatch ngram_vocab.sbatch <name>=<share> ...        name "artur": the ARTUR training transcripts; writes models/words_<name>_full.binary
set -euo pipefail
cd $PAPER
C="$TEXT_COLLECTION"; mapfile -t NUK < <(find "$C/nuk_cleaned" -name '*.jsonl' | sort)
for item in "$@"; do
  name=${item%%=*} share=${item##*=} T=$SCRATCH/$name; mkdir -p "$T"
  if [ "$name" = artur ]; then sed -E 's/<[a-z]+>/ /g; s/ +/ /g; s/^ //; s/ $//' <(python3 -c '
import json
for l in open("../../datasets/artur/v1.0/nemo/train.nemo", encoding="utf-8"): print(json.loads(l)["text"])') | grep -v '^$' > "$T/text"
  else ./tools/ngram_text work/refs.tsv 6 "$share" "$C"/slovene_corpora/*.jsonl work/wikipedia_sl.jsonl "$C/omf.jsonl" "${NUK[@]}" > "$T/text" 2> logs/ngram_text_${name}_full.log; fi
  wc "$T/text"; time ./tools/bin/lmplz -o 4 -S 40G -T "$T/" --discount_fallback < "$T/text" > "$T/full.arpa"; head -6 "$T/full.arpa"
  time ./tools/bin/build_binary -T "$T/" -S 40G trie "$T/full.arpa" "$T/m.binary"; cp "$T/m.binary" models/words_${name}_full.part; mv models/words_${name}_full.part models/words_${name}_full.binary; ls -la models/words_${name}_full.binary; rm -r "$T"; date
done
