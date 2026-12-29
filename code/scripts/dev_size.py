"""How much transcribed development speech do the two weights of rescoring need?

alpha and beta are chosen on random subsets of ARTUR dev (200 draws per size) and applied to the six test sets (plain lists, N = 100).
Usage: dev_size.py <scorer>[,...]        writes results/tables/dev_size.csv"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS
from make_lists import MANIFESTS
from tune import load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
ALPHAS, BETAS = np.arange(0, 1.61, 0.1), np.arange(-0.6, 1.61, 0.2)


def errors(task):
    scorer, corpus = task
    llm = load_scores("plain", scorer, corpus, mmap_mode="r")
    first, second, chars, e = matrices(pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "==", corpus)]), llm, 100)
    rows, out = np.arange(len(first)), np.zeros((len(ALPHAS), len(BETAS), len(first)), dtype=np.int16)
    for i, a in enumerate(ALPHAS):
        base = first + a * second
        for j, b in enumerate(BETAS):
            out[i, j] = e[rows, (base + b * chars).argmax(1)]
    return corpus, out if corpus == "ARTUR-dev" else out.sum(2)


if __name__ == "__main__":
    seconds = np.array([json.loads(line)["duration"] for line in open(MANIFESTS["ARTUR-dev"], encoding="utf-8")])
    rows = []
    for scorer in sys.argv[1].split(","):
        with ProcessPoolExecutor(4) as pool:
            e = dict(pool.map(errors, [(scorer, c) for c in ("ARTUR-dev", *TESTS)]))
        mean = np.mean([100 * e[c] / WORDS[c].sum() for c in TESTS], 0)
        rng = np.random.default_rng(0)
        for n in (50, 100, 200, 500, 1000, 3000, len(seconds)):
            got, minutes = [], []
            for _ in range(200 if n < len(seconds) else 1):
                pick = rng.choice(len(seconds), n, replace=False)
                total = e["ARTUR-dev"][:, :, pick].sum(2)
                got.append(mean[np.unravel_index(total.argmin(), total.shape)])
                minutes.append(seconds[pick].sum() / 60)
            rows.append(dict(scorer=scorer, utterances=n, minutes=np.mean(minutes), mean_wer=np.mean(got), low=np.percentile(got, 5), high=np.percentile(got, 95)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/dev_size.csv", index=False)
    print(t.round(2).to_string(index=False))
