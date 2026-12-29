#!/bin/bash
#SBATCH --job-name=csl-order-build
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=none
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Word n-gram model of another order from the 10% sample, not pruned, as the 4-gram model. Usage: order_build.sbatch <order>
set -euo pipefail; cd $PAPER; o=$1 T=$SCRATCH; hostname; date; df -h "$T" | tail -1
[ "$(df --output=avail -BG "$T" | tail -1 | tr -dc 0-9)" -gt 450 ] || { echo "FAILED: not enough space on the local disk"; exit 1; }
time ./tools/bin/lmplz -o $o -S 40G -T "$T/" --discount_fallback < work/round13/text_10pct.txt > "$T/m.arpa"; head -$((o+2)) "$T/m.arpa"; ls -la "$T/m.arpa"; date
time ./tools/bin/build_binary -T "$T/" -S 40G trie "$T/m.arpa" "$T/m.binary"; cp "$T/m.binary" models/words_10pct_o$o.part; mv models/words_10pct_o$o.part models/words_10pct_o$o.binary; ls -la models/words_10pct_o$o.binary; date
