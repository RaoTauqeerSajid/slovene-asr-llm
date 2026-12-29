"""Differences that are not simple pairs of systems over all six test sets: how much more did adaptation help one size than another, and the main differences on the three test sets
whose groups for the bootstrap are most reliable (ARTUR, Gos VideoLectures, Sofes; Common Voice has no speaker labels, FLEURS is grouped by sentence, VoxPopuli has 15 speakers).
Usage: more_pairs.py        after compare.py; writes results/tables/{gain_by_size,three_sets,extra_pairs}.csv (100,000 draws, the same as in compare.py)"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import compare
from evaluate import TESTS, WORDS, _wer_draws, interval

OUT = Path(__file__).resolve().parents[1] / "results/tables"
THREE = ("ARTUR", "GVL", "Sofes")
PAIRS = [("SlovenianGPT", "recogniser"), ("word fusion", "recogniser"), ("mapping", "recogniser"), ("correction", "recogniser"), ("speech", "recogniser"), ("SlovenianGPT", "word fusion"), ("word fusion", "EuroLLM-9B"), ("word fusion + SlovenianGPT", "SlovenianGPT"),
         ("word fusion + SlovenianGPT", "word fusion"), ("word fusion + SlovenianGPT, N=10", "word fusion + SlovenianGPT"), ("mapping", "SlovenianGPT, N=10"), ("GaMS-2B", "Gemma-2-27B"), *compare.PARENTS.items()]
EXTRA = [(f"word fusion > {m}, N=10", "word fusion + GaMS-9B, N=10") for m in ("gams-9b-whisper-ctc-h2t", "gams-9b-ctc-h2t-128-64")]  # not among the 382 comparisons

if __name__ == "__main__":
    systems = compare.load()
    names = sorted({x for p in PAIRS + EXTRA for x in p})
    with ProcessPoolExecutor(4) as pool:
        draws = np.stack(list(pool.map(_wer_draws, [(c, [systems[n][c] for n in names], np.ones(len(WORDS[c]), bool), 0) for c in TESTS])))
    wer = np.array([[100 * systems[n][c].sum() / WORDS[c].sum() for n in names] for c in TESTS])

    def difference(terms, sets=TESTS):
        k = [TESTS.index(c) for c in sets]
        low, high = interval(sum(s * draws[k, names.index(x)].mean(0) for x, s in terms))
        return dict(difference=sum(s * wer[k, names.index(x)].mean() for x, s in terms), low=low, high=high)

    size = [dict(larger_gain=a, smaller_gain=b) | difference([(f"Gemma-2-{a}", 1), (f"GaMS-{a}", -1), (f"Gemma-2-{b}", -1), (f"GaMS-{b}", 1)]) for a, b in (("2B", "9B"), ("2B", "27B"), ("9B", "27B"))]
    pd.DataFrame(size).to_csv(OUT / "gain_by_size.csv", index=False)
    pd.DataFrame([dict(system=a, against=b, wer=wer[:, names.index(a)].mean(), wer_against=wer[:, names.index(b)].mean()) | difference([(a, 1), (b, -1)]) for a, b in EXTRA]).to_csv(OUT / "extra_pairs.csv", index=False)
    rows = []
    for a, b in PAIRS:
        six, three = difference([(a, 1), (b, -1)]), difference([(a, 1), (b, -1)], THREE)
        rows.append(dict(system=a, against=b) | six | {f"{k}_three": v for k, v in three.items()})
    pd.DataFrame(rows).to_csv(OUT / "three_sets.csv", index=False)
    print(pd.DataFrame(size).round(3).to_string(index=False), "\n", pd.DataFrame(rows).round(3).to_string(index=False))
