#!/bin/bash
#SBATCH --job-name=csl-r3-sums
#SBATCH --account=<account>
#SBATCH --partition=dev
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# List of the files of the text collection, so that the same version can be recognised: name, size in bytes, date, SHA-256. Writes results/text_collection_files.tsv
cd $PAPER
C="$TEXT_COLLECTION"
{ printf 'file\tbytes\tdate\tsha256\n'
  { find "$C/slovene_corpora" "$C/nuk_cleaned" "$C/omf.jsonl" -name '*.jsonl' -print0; printf '%s\0' "$PWD/work/wikipedia_sl.jsonl"; } | sort -z | xargs -0 -P 8 -I{} sh -c 'printf "%s\t%s\t%s\t%s\n" "$1" "$(stat -L -c %s "$1")" "$(date -r "$1" +%F)" "$(sha256sum "$1" | cut -d" " -f1)"' _ {} | sed "s|^$C/||; s|^$PWD/work/||" | sort
} > results/text_collection_files.part && mv results/text_collection_files.part results/text_collection_files.tsv
wc -l results/text_collection_files.tsv
