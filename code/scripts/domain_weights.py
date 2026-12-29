"""How much is lost because alpha and beta are chosen on ARTUR only and not on each domain?

For each test set, the WER with the weights from ARTUR dev is compared with the best WER that any weights on the same grid could
reach on this very test set. The second number uses test data, so it is an upper bound for the analysis and never a result of ours.

Usage: domain_weights.py <scorer>[,...]        writes results/tables/domain_weights.csv
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, first_pass
from tune import load_scores, matrices, search

HERE = Path(__file__).resolve().parents[1]
N = 100


def best_on_domain(task):
    scorer, corpus = task
    frame = pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "==", corpus)])
    m = matrices(frame, load_scores("plain", scorer, corpus, mmap_mode="r"), N)
    total, a, b = search(m)  # the whole grid of tune.py
    return scorer, corpus, a, b, 100 * total / WORDS[corpus].sum()


if __name__ == "__main__":
    scorers = sys.argv[1].split(",")
    base = first_pass("plain", "", "")["errors"]
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for scorer, corpus, a, b, bound in pool.map(best_on_domain, [(s, c) for s in scorers for c in TESTS]):
            r = pickle.load(open(HERE / f"results/rescoring/plain__{scorer}.pkl", "rb"))[N]
            alone, ours = (100 * e[corpus].sum() / WORDS[corpus].sum() for e in (base, r["errors"]))
            rows.append(dict(scorer=scorer, corpus=corpus, alone=alone, artur_weights=ours, change=100 * (ours / alone - 1), bound=bound, lost=ours - bound,
                             alpha_dev=r["alpha"], beta_dev=r["beta"], alpha_domain=a, beta_domain=b))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "results/tables/domain_weights.csv", index=False)
    print(table.round(2).to_string(index=False))
    print(table.groupby("scorer")[["alone", "artur_weights", "bound", "lost"]].mean().round(3).to_string())
