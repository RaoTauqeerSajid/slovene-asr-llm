"""Score the public multilingual recognisers (step 6) with the same rules as everything else.

The models prefer digits while the references spell numbers out, so digits are first written as Slovene words (numbers_sl.py; this
variant was the best of three on 2,000 development utterances). Common Voice, FLEURS and VoxPopuli are also scored on their official
test splits, because these models may have been trained on the other splits.

Usage: public_asr.py        writes results/asr_errors.pkl {model: {set: errors per utterance}} and results/tables/public_asr.csv
"""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, first_pass, refs
from make_lists import MANIFESTS
from numbers_sl import spell_numbers
from scoring import clean, word_errors

HERE = Path(__file__).resolve().parents[1]
MODELS = ("whisper-large-v3", "canary-1b-v2", "parakeet-tdt-0.6b-v3")


def score(task):
    model, corpus = task
    file = HERE / f"results/asr/{model}/{corpus}.parquet"
    if not file.exists():
        return model, corpus, None
    texts = pd.read_parquet(file).sort_values("utt").text.tolist()
    return model, corpus, np.array([word_errors(r, clean(spell_numbers(t or ""))) for r, t in zip(refs(corpus), texts, strict=True)], dtype=np.int32)


def official_test(corpus):
    """True for utterances of the official test split (the folder name in the audio path)."""
    return np.array(["/audio/test/" in json.loads(line)["audio_filepath"] for line in open(MANIFESTS[corpus], encoding="utf-8")])


if __name__ == "__main__":
    errors = {m: {} for m in MODELS}
    with ProcessPoolExecutor(9) as pool:
        for model, corpus, e in pool.map(score, [(m, c) for m in MODELS for c in TESTS]):
            if e is not None:
                errors[model][corpus] = e
    pickle.dump(errors, open(HERE / "results/asr_errors.pkl", "wb"))
    ours = {"RSDO alone": first_pass("plain", "", "")["errors"], "RSDO + 4-gram": first_pass("4gram", "", "")["errors"]}
    best = pickle.load(open(HERE / "results/rescoring/plain__SlovenianGPT.pkl", "rb"))[100]["errors"]
    ours["RSDO + SlovenianGPT"] = {c: best[c] for c in TESTS}
    masks = {c: official_test(c) for c in ("CV", "FLEURS", "VoxPopuli")}
    rows = []
    for name, e in {**ours, **errors}.items():
        row = {"system": name, **{c: 100 * e[c].sum() / WORDS[c].sum() for c in TESTS if c in e}}
        row["mean"] = np.mean([row[c] for c in TESTS]) if all(c in e for c in TESTS) else np.nan
        row.update({f"{c} test split": 100 * e[c][m].sum() / WORDS[c][m].sum() for c, m in masks.items() if c in e})
        rows.append(row)
    table = pd.DataFrame(rows)
    (HERE / "results/tables").mkdir(exist_ok=True)
    table.to_csv(HERE / "results/tables/public_asr.csv", index=False)
    pd.set_option("display.width", 220)
    print({c: int(m.sum()) for c, m in masks.items()})
    print(table.round(2).to_string(index=False))
