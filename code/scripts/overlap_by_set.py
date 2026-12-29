"""Is the gain of rescoring larger on test sentences that occur in Slovene text? Relative change of WER per test set and overlap group.

A language model that has never seen the test sentences serves as a control: the word 4-gram models were trained on the same text collection
after every sentence with a test reference had been removed (ngram_text.cpp). If such a model also gains more on the verbatim sentences,
the difference comes from the kind of sentence and not from memory. "gap against control" is the difference between the two gaps.

Usage: overlap_by_set.py <scorer>[,...] [<groups.pkl> <output.csv>]        "word fusion": the search with the word 4-gram model
       writes results/tables/overlap_by_set.csv (intervals: cluster bootstrap, 100,000 draws; the same draws for all scorers and groups)"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, clusters, first_pass, interval

HERE = Path(__file__).resolve().parents[1]
DRAWS, BLOCK, CONTROL = 100_000, 5_000, "Words-all"


def one_set(job):
    """All rows of one test set, scorer by scorer."""
    c, scorers, groups, base = job
    errors = {s: pickle.load(open(HERE / f"results/rescoring/plain__{s}.pkl", "rb"))[100]["errors"][c] if s != "word fusion" else first_pass("words", "", "")["errors"][c] for s in scorers}
    names = [n for n in ("verbatim", "partial", "clean", "short") if WORDS[c][groups == n].sum() >= 800]
    g, rng = clusters(c), np.random.default_rng(TESTS.index(c))
    k = g.max() + 1
    table = np.stack([np.bincount(g, v * (groups == n), k) for v in (base, *errors.values()) for n in names], 1)
    x = np.concatenate([rng.multinomial(k, np.full(k, 1 / k), size=BLOCK) @ table for _ in range(DRAWS // BLOCK)])
    alone, out, control = x[:, : len(names)], {}, None
    for i, s in enumerate(scorers, 1):
        e, rows = errors[s], []
        change = {n: 100 * (e[groups == n].sum() / base[groups == n].sum() - 1) for n in names}
        draws = {n: 100 * (x[:, i * len(names) + j] / alone[:, j] - 1) for j, n in enumerate(names)}
        for n in names:
            m = groups == n
            words = int(WORDS[c][m].sum())
            lo, hi = interval(draws[n])
            rows.append(dict(scorer=s, corpus=c, group=n, utterances=int(m.sum()), words=words, alone=100 * base[m].sum() / words, rescored=100 * e[m].sum() / words, change=change[n], low=lo, high=hi))
        if "verbatim" in names and "clean" in names:
            d, value = draws["verbatim"] - draws["clean"], change["verbatim"] - change["clean"]
            lo, hi = interval(d)
            rows.append(dict(scorer=s, corpus=c, group="verbatim - clean", change=value, low=lo, high=hi))
            if s == CONTROL:
                control = d, value
            elif control is not None:
                lo, hi = interval(d - control[0])
                rows.append(dict(scorer=s, corpus=c, group="gap against control", change=value - control[1], low=lo, high=hi))
        out[s] = rows
    return out


if __name__ == "__main__":
    groups_file, output = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else (HERE / "results/overlap/groups.pkl", HERE / "results/tables/overlap_by_set.csv")
    groups = pickle.load(open(groups_file, "rb"))["any"]
    scorers = sorted(sys.argv[1].split(","), key=lambda s: s != CONTROL)  # the control first
    base = first_pass("plain", "", "")["errors"]
    with ProcessPoolExecutor(3) as pool:
        parts = dict(zip(TESTS, pool.map(one_set, [(c, scorers, groups[c], base[c]) for c in TESTS])))
    table = pd.DataFrame([r for s in scorers for c in TESTS for r in parts[c][s]])
    table.to_csv(output, index=False)
    p = table.assign(x=[f"{r.change:.1f} [{r.low:.1f}, {r.high:.1f}]" for r in table.itertuples()]).pivot(index=["scorer", "corpus"], columns="group", values="x")
    pd.set_option("display.width", 220, "display.max_columns", 10)
    print(p[["verbatim", "partial", "clean", "short", "verbatim - clean", "gap against control"]].fillna("").to_string())
