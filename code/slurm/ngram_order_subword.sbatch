#!/bin/bash
#SBATCH --job-name=csl-order-sub
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=none
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=$PAPER/logs/%x-%j.log
# Does the order of the subword n-gram model matter? Orders 3, 5 and 6 from the same training text and with the same steps as the 4-gram model
# (weights: 90 points, width 10; lists: width 100). Order 4 is built again only to check that this procedure gives the model of the paper.
source $PAPER/slurm/env.sh
no_gpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"${RUN[@]}" bash -c '
set -e; hostname; date; T=models/artur_train_events_mapped.txt; mkdir -p /tmp/lm
for o in 3 4 5 6; do tools/bin/lmplz -o $o -S 8G -T /tmp/lm/ --discount_fallback < $T > /tmp/lm/o$o.arpa 2> /tmp/lm/log; head -$((o+2)) /tmp/lm/o$o.arpa; done
for o in 3 5 6; do tools/bin/build_binary trie /tmp/lm/o$o.arpa models/artur_o$o.binary > /dev/null 2>&1; done
cmp /tmp/lm/o4.arpa models/artur_4gram_events.arpa && echo "CHECK: order 4 is identical to the model of the paper"
A=0.25,0.5,0.75,1,1.25,1.5,1.75,2,2.5,3; B=-1,0,0.5,1,1.5,2,2.5,3,4
for o in 3 5 6; do
  python scripts/beam_decode.py sweep --lm /paper/models/artur_o$o.binary --width 10 --alphas=$A --betas=$B
  read a b <<< $(sed -n 2p results/sweep_artur_o${o}_width10.csv | cut -d, -f1,2 | tr , " ")
  python scripts/beam_decode.py lists --name subword_o$o --widths 100 --lm /paper/models/artur_o$o.binary --alpha $a --beta $b
done; date'
