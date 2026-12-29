# Integrating large language models into Slovene speech recognition: programs and results

Programs and result tables for the paper "Integrating large language models into speech recognition for a less-resourced language: A controlled comparison for Slovene" (T. Sajid, A. Klemen, M. Bajec).

| Path | Contents |
|---|---|
| `code/scripts/` | programs for the search, rescoring, prompting, scoring, statistics and figures; `run_all.sh` lists the analyses in their order |
| `code/slurm/` | job files. The paths of our computers were replaced by `$BASE`, `$PAPER` and similar names |
| `results/word_errors.parquet` | word errors of the systems in every test utterance |
| `results/tables/` | all result tables, including weights (`all_configurations.csv`) and comparisons |
| `results/fusion_weights/`, `results/speed/` | search for the weights of the word n-gram fusion; time measurements |
| `final_test/` | final test on ROG-dialog 2.0: plan, frozen weights, preparation of the recordings, word errors |
| `VERSIONS.md` | versions of the programs and libraries |

## Recalculating a result

WER of a system on a test set: the sum of its column in `results/word_errors.parquet` divided by the sum of `reference_words`. The mean WER is the plain average of the six test sets.

## Related repositories

- Training of the mapping and speech models, original prompts: https://github.com/aklemen/slollmasr
- Fine-tuned and speech-augmented models: https://huggingface.co/aklemen

## Large files

The release `v1.0` of this repository holds the files that are too large for the repository itself. Unpack them in one folder; `DATA_README.md` describes every file, and `SHA256SUMS.txt` has the checksums.

| File | Contents |
|---|---|
| `hypotheses_and_scores.tar` | N-best lists of all searches and the scores of all language models |
| `mapping_model_gams-9b_one_recogniser.tar` | adapter of the mapping model GaMS-9B trained on the lists of one recogniser |
| `outputs_final_test_and_splits.tar.gz` | answers of the LLMs, all data of the final test, lists of the utterances, settings of the second recogniser |

## Not included

The recordings and reference transcripts belong to the corpora and have to be taken from there. The text collection cannot be passed on, because its sources have licences of their own. The word n-gram models are not released for the same reason; the programs show how they were built.

## Licence

Programs (`code/`, `final_test/*.sbatch`, `final_test/*.py`): MIT licence, see `LICENSE`. All other files, including the results and the data in the release: Creative Commons Attribution 4.0 International (CC BY 4.0), see `LICENSE-DATA`. Exception: the adapter of the mapping model was derived from GaMS-9B, which is based on Gemma 2, and is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms). The speech corpora keep their own licences.
