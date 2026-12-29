"""WER of all sentences that were not found, counted over all words together (the six test sets have very different numbers of such sentences).
Usage: unseen_pooled.py        writes results/tables/unseen_pooled.csv (100,000 draws, the same as in compare.py)"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import compare
from evaluate import TESTS, WORDS, interval, sums

HERE = Path(__file__).resolve().parents[1]
NAMES = ["recogniser", "SlovenianGPT", "word fusion", "Words-all", "word fusion + SlovenianGPT", "GaMS-1B", "GaMS-9B", "EuroLLM-9B"]


def one(job):
    c, columns = job
    return sums(c, columns)


if __name__ == "__main__":
    S = compare.load()
    group = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for part in ("not found", "five or more words"):
            m = {c: np.asarray(group[c]) == "clean" if part == "not found" else np.asarray(group[c]) != "short" for c in TESTS}
            x = sum(pool.map(one, [(c, [WORDS[c] * m[c]] + [S[n][c] * m[c] for n in NAMES]) for c in TESTS]))
            w = sum((WORDS[c] * m[c]).sum() for c in TESTS)
            e = [sum((S[n][c] * m[c]).sum() for c in TESTS) for n in NAMES]
            for i, n in enumerate(NAMES):
                low, high = interval(100 * (x[:, 1 + i] / x[:, 1] - 1))
                rows.append(dict(part=part, system=n, words=w, wer=100 * e[i] / w, change=100 * (e[i] / e[0] - 1), low=low, high=high))
    t = pd.DataFrame(rows); t.to_csv(HERE / "results/tables/unseen_pooled.csv", index=False); print(t.round(3).to_string(index=False))
