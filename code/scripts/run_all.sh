#!/bin/bash
# All analyses and tables from the finished outputs, in the right order, with at most four processes at a time. Logs in work/logs2/.
# Usage: scripts/run_all.sh [first step [last step]]        steps: 1 main table, 2 lists, 3 comparisons, 4 known sentences, 5 weights, 6 errors and speakers, 7 speed and models, 8 text and figures
cd "$(dirname "$0")/.." || exit 1
[ "$(hostname)" != login ] || { echo "Not on the login node. Use: sbatch slurm/cpu.sbatch 'bash scripts/run_all.sh'"; exit 1; }
export PYTHONPATH=$PWD/.venv/lib/python3.10/site-packages  # the .venv does not start on every node
mkdir -p work/logs2; from=${1:-1}; to=${2:-8}
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2  # four processes with two threads each
run() { local name=$1 t; shift; t=$(date +%s); python3 scripts/"$name".py "$@" > work/logs2/"$name".txt 2>&1 && echo "  $name: $(($(date +%s) - t)) s" || { echo "  $name: FAILED"; tail -3 work/logs2/"$name".txt; }; grep -h "^NOTE\|NOT WRITTEN" work/logs2/"$name".txt; }
step() { [ "$1" -ge "$from" ] && [ "$1" -le "$to" ] && echo "step $1, $2 ($(date +%H:%M))"; }
llms=$(ls results/rescoring/plain__*.pkl | sed 's/.*plain__//; s/.pkl//' | grep -v "^Words\|SloBERTa" | paste -sd,)
canary=$(ls scores/canary/*.npy | sed 's/.*\///; s/.npy//' | paste -sd,)
if step 1 "main table"; then run evaluate; fi
speech=$(python3 -c "import pickle; print(next(c['label'] for c in pickle.load(open('results/tables/chosen.pkl','rb')) if c['method']=='SALM'))")  # chosen in step 1
if step 2 "lists"; then run same_length & run list_limits & run numbers_in_text & run official_splits & wait; run public_digits; run canary_rescore "$canary" & run fusion_errors words_10pct words_1pct words_artur words_no_penalty words_10pct_no_penalty words_unfiltered words_unfiltered_same_weights & run llm_only & wait; run salm_pieces "$speech" & run canary_long_lists & wait; fi
if step 3 "comparisons"; then run compare; run more_pairs; run filter_effect; run new_corpus; run final_test_checks; fi
if step 4 "known sentences"; then run overlap_groups; run overlap_results; run overlap_by_set "$llms,Words-all,Words-artur,word fusion"; run overlap_pooled; run unseen; run unseen_pooled; run dev_overlap; run dev_choice; fi
if step 5 "weights"; then run domain_weights "$llms"; run dev_size SlovenianGPT,GaMS-1B; run close_choices & run rule_checks & run introductions & run short_utterances & wait; fi
if step 6 "errors and speakers"; then run by_duration & run other_measures & run error_analysis & run endings & wait; run seen_recordings; run by_sex & run one_speaker_out & run broken_answers & wait; run early_stop & run training_membership & wait; fi
if step 7 "speed and models"; then run speed_table & run ngram_sizes & run revisions & run mapping_split & [ -f lists/check_program/VoxPopuli_width100.tsv ] && run check_program compare & wait; fi
if step 8 "figures"; then run figures; fi
echo "finished $(date +%H:%M)"
