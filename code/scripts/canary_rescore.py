"""Rescoring with the second recogniser (Canary-1B-v2): weights from ARTUR dev, applied unchanged to the test sets.

For every language model and N: dev and test WER; also the first pass alone, the first pass with its own length term (no language model), the
best possible choice for every N, and the WER on the official test splits of the corpora that Canary was trained on.
Usage: canary_rescore.py <scorer>[,...]        needs lists/canary_clean.parquet and scores/canary/<scorer>.npy; writes results/tables/canary.csv
and results/canary_errors.pkl {system: {set: errors}}"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, bootstrap, interval
from public_asr import official_test
from tune import choose, matrices, search

HERE = Path(__file__).resolve().parents[1]
SIZES = (5, 10, 20, 40)


def run(task):
    scorer, n = task
    f = pd.read_parquet(HERE / "lists/canary_clean.parquet")
    llm = np.load(HERE / f"scores/canary/{scorer}.npy") if scorer else np.zeros(f.text_id.max() + 1)
    m = {c: matrices(g, llm, n) for c, g in f.groupby("set", sort=False)}
    dev = m["ARTUR-dev"]
    if scorer:
        _, a, b = search(dev)
    else:
        _, a, b = search(dev, alphas=[0.0])
    return (scorer or "length only"), n, a, b, {c: choose(x, a, b) for c, x in m.items()}


if __name__ == "__main__":
    scorers = sys.argv[1].split(",")
    f = pd.read_parquet(HERE / "lists/canary_clean.parquet")
    TESTS = [c for c in TESTS if c in set(f["set"])]  # those that are decoded
    first = {c: g[g["rank"] == 0].sort_values("utt").errors.to_numpy() for c, g in f.groupby("set")}
    best = {n: {c: g.groupby("utt").errors.min().to_numpy() for c, g in f[f["rank"] < n].groupby("set")} for n in SIZES}
    greedy = pickle.load(open(HERE / "results/asr_errors.pkl", "rb"))["canary-1b-v2"]
    results = [("greedy", 1, np.nan, np.nan, greedy), ("first hypothesis", 1, np.nan, np.nan, first), *(("best possible", n, np.nan, np.nan, best[n]) for n in SIZES)]
    with ProcessPoolExecutor(4) as pool:
        results += list(pool.map(run, [(s, n) for s in (None, *scorers) for n in SIZES]))
    masks = {c: official_test(c) for c in ("CV", "FLEURS", "VoxPopuli") if c in TESTS}
    rows, keep = [], {}
    for name, n, a, b, e in results:
        w = {c: 100 * e[c].sum() / WORDS[c].sum() for c in TESTS}
        split = {f"{c} test split": 100 * e[c][m].sum() / WORDS[c][m].sum() for c, m in masks.items()}
        rows.append(dict(system=name, N=n, alpha=a, beta=b, dev=100 * e["ARTUR-dev"].sum() / WORDS["ARTUR-dev"].sum() if "ARTUR-dev" in e else np.nan, **w, mean=np.mean(list(w.values())), **split,
                         mean_unseen=np.mean([*(w[c] for c in ("ARTUR", "GVL", "Sofes") if c in w), *split.values()])))
        keep[name, n] = {c: e[c] for c in TESTS}
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/canary.csv", index=False)
    pickle.dump(keep, open(HERE / "results/canary_errors.pkl", "wb"))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(2).to_string(index=False))
    # one list length per system, chosen on dev, and the paired differences between them
    chosen = t[t.alpha.notna()].sort_values("dev").groupby("system", sort=False).first().N.to_dict()
    names = ["greedy", *chosen]
    draws = bootstrap([dict(errors=keep[s, chosen.get(s, 1)]) for s in names])
    mean = {s: t[(t.system == s) & (t.N == chosen.get(s, 1))]["mean"].iloc[0] for s in names}
    pairs = [(s, r) for s in chosen if s != "length only" for r in ("length only", "greedy")] + [("length only", "greedy")] + [(a, b) for a, b in (("GaMS-9B", "Gemma-2-9B"), ("SlovenianGPT", "GaMS-1B"), ("SlovenianGPT", "Words-all")) if a in chosen and b in chosen]
    rows = []
    same = [(s, n) for n in (5, 10) for s in ("SlovenianGPT", "GaMS-1B", "Words-all") if (s, n) in keep]  # with the same number of hypotheses on both sides
    other = bootstrap([dict(errors=keep[k]) for k in (*same, ("length only", 5), ("length only", 10))])
    for i, (s, n) in enumerate(same):
        lo, hi = interval(other[i] - other[len(same) + (n == 10)])
        a, b = (t[(t.system == x) & (t.N == n)]["mean"].iloc[0] for x in (s, "length only"))
        rows.append(dict(system=s, N=n, against="length only", N_against=n, wer=a, wer_against=b, difference=a - b, low=lo, high=hi, relative=100 * (a / b - 1), same_N=True))
    for a, b in pairs:
        lo, hi = interval(draws[names.index(a)] - draws[names.index(b)])
        rows.append(dict(system=a, N=chosen.get(a, 1), against=b, N_against=chosen.get(b, 1), wer=mean[a], wer_against=mean[b], difference=mean[a] - mean[b], low=lo, high=hi, relative=100 * (mean[a] / mean[b] - 1)))
    p = pd.DataFrame(rows)
    p.to_csv(HERE / "results/tables/canary_pairs.csv", index=False)
    print(p.round(2).to_string(index=False))
