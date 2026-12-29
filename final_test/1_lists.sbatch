#!/bin/bash
#SBATCH --account=<account>
#SBATCH --partition=frida
#SBATCH --gres=gpu:1
#SBATCH --exclude=apl,axa
#SBATCH --output=$PAPER/logs/%x-%j.log
#SBATCH --job-name=csl-r4-rog1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=01:30:00
source $PAPER/work/round4/rogroot/env.sh
set -eo pipefail; hostname; date
"${RUN[@]}" python scripts/logprobs.py
"${RUN[@]}" bash -c 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python scripts/greedy.py && python scripts/beam_decode.py lists --name plain --widths 100 && python scripts/beam_decode.py lists --name 4gram --widths 100 --lm /paper/models/artur_4gram_events.binary --alpha 1.25 --beta 0.5'
cd $P; cp models/words_full.binary "$SCRATCH/m.binary"
for x in "words 0.600:0.160 23.025851" "words_no_penalty 0.400:0.280 0"; do set -- $x; mkdir -p $ROOT/lists/$1
  ./tools/word_beam work/pieces.txt $ROOT/logprobs/ROG.npy $ROOT/logprobs/ROG.offsets.npy "$SCRATCH/m.binary" 100 24 $2 $ROOT/lists/$1/ROG_width100.tsv unk=$3; done; rm "$SCRATCH/m.binary"
"${RUN[@]}" bash -c 'python scripts/make_lists.py plain && python -c "import pandas as pd; print(len(pd.read_parquet(\"work/texts.parquet\")))" > work/plain_texts.txt && python scripts/make_lists.py 4gram,words,words_no_penalty && python scripts/ngram_score.py models/words_all.binary work/texts.parquet scores/Words-all.npy && mkdir -p scores/raw && cp scores/Words-all.npy scores/raw/ && python scripts/words_scores.py words && python scripts/words_scores.py words_no_penalty'
date
