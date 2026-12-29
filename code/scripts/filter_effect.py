"""How much would the word 4-gram model have gained from the test sentences in its training text? The search with the model trained on everything against the search with the model of the paper.
"Same weights": with the weights of the model of the paper, because the development set is also in its training text. Only a diagnosis: its intervals are not corrected, and it does not belong to the comparisons of compare.py.
Usage: filter_effect.py        after fusion_wer.py and fusion_errors.py for words_unfiltered and words_unfiltered_same_weights (word_fusion.py --weights=0.6:0.16); writes results/tables/filter_effect.csv (100,000 draws, the same as in compare.py)"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import compare
from evaluate import TESTS, WORDS, _wer_draws, interval

HERE = Path(__file__).resolve().parents[1]
FOUR = ("ARTUR", "CV", "GVL", "VoxPopuli")  # test sets with enough sentences of both kinds, as in the paper
NAMES = ["unfiltered", "word fusion", "SlovenianGPT", "recogniser", "unfiltered, same weights"]
PAIRS = [("unfiltered", "word fusion"), ("unfiltered", "SlovenianGPT"), ("word fusion", "SlovenianGPT"), ("unfiltered, same weights", "word fusion"), ("unfiltered, same weights", "SlovenianGPT")]

if __name__ == "__main__":
    systems = compare.load() | {k: pickle.load(open(HERE / f"results/fusion/{f}_errors.pkl", "rb")) for k, f in (("unfiltered", "words_unfiltered"), ("unfiltered, same weights", "words_unfiltered_same_weights"))}
    group = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
    parts = {"all": (TESTS, lambda c: np.ones(len(WORDS[c]), bool)), "not found": (TESTS, lambda c: np.asarray(group[c]) == "clean"),
             "verbatim, four sets": (FOUR, lambda c: np.asarray(group[c]) == "verbatim"), "not found, four sets": (FOUR, lambda c: np.asarray(group[c]) == "clean")}
    parts |= {c: ((c,), parts["all"][1]) for c in TESTS}
    jobs = [(c, [systems[n][c] for n in NAMES], mask(c), 0) for sets, mask in parts.values() for c in sets]
    with ProcessPoolExecutor(8) as pool:
        draws = iter(list(pool.map(_wer_draws, jobs)))
    rows = []
    for part, (sets, mask) in parts.items():
        d = np.mean([next(draws) for _ in sets], 0)
        w = np.mean([[100 * (systems[n][c] * mask(c)).sum() / (WORDS[c] * mask(c)).sum() for n in NAMES] for c in sets], 0)
        for a, b in PAIRS:
            i, j = NAMES.index(a), NAMES.index(b)
            low, high = interval(d[i] - d[j])
            rows.append(dict(part=part, system=a, against=b, wer=w[i], wer_against=w[j], recogniser=w[3], difference=w[i] - w[j], low=low, high=high))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/filter_effect.csv", index=False)
    print(t.round(3).to_string(index=False))
