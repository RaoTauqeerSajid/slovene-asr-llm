"""Rescoring: choose alpha and beta on ARTUR dev, then apply them unchanged to the six test sets.

    score(W) = first-pass score + alpha * log P_LLM(W) + beta * characters(W)

alpha (0 to 2, steps of 0.02) and beta (-1 to 3, steps of 0.04) are searched jointly on the whole grid to minimise the errors on dev. Of several points
with the same number of errors, the one with the smallest alpha is taken, then the one with the smallest beta. Test data are never used to choose.

Usage: tune.py <list name> <scorer>[,<scorer>...]     reads lists/<list>_clean.parquet and scores/<scorer>.npy
Writes results/rescoring/<list>__<scorer>.pkl: {N: {alpha, beta, dev_wer, errors: {corpus: per-utterance errors}}}
"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
SIZES = (5, 10, 50, 100)


def score_file(lists, scorer):
    """Scores for the lists of the word 4-gram fusion can stand in a folder of their own (trie_score.py)."""
    own = HERE / f"scores/{lists}/{scorer}.npy"
    return own if own.exists() else HERE / f"scores/{scorer}.npy"


def load_scores(lists, scorer, corpus="", **more):
    """Scores of the texts. Where the scores of a text differ between the lists in which it stands (trie_score.py), the development set has a file of its own."""
    file = score_file(lists, scorer)
    own = file.with_suffix(".dev.npy")
    return np.load(own if corpus == "ARTUR-dev" and own.exists() else file, **more)


def matrices(frame, llm, n):
    """Utterance x rank matrices, padded with a score of -inf where an utterance has fewer than n hypotheses."""
    frame = frame[frame["rank"] < n]
    shape = (frame.utt.max() + 1, n)
    at = (frame.utt.to_numpy(), frame["rank"].to_numpy())
    first, second, chars = np.full(shape, -np.inf), np.zeros(shape), np.zeros(shape)
    errors = np.zeros(shape, dtype=np.int32)
    first[at], second[at], chars[at], errors[at] = frame.score, llm[frame.text_id], frame.chars, frame.errors
    return first, second, chars, errors


def choose(m, alpha, beta):
    first, second, chars, errors = m
    best = (first + alpha * second + beta * chars).argmax(1)
    return errors[np.arange(len(best)), best]


ALPHAS, BETAS = np.round(np.arange(101) * 0.02, 2), np.round(np.arange(101) * 0.04 - 1, 2)


def search(m, alphas=ALPHAS, betas=BETAS):
    first, second, chars, errors = m
    rows, best = np.arange(len(first)), (np.inf, 0.0, 0.0)
    for a in alphas:
        base = first + a * second
        for b in betas:
            total = errors[rows, (base + b * chars).argmax(1)].sum()
            if total < best[0]:
                best = (int(total), float(a), float(b))
    return best


def run(task):
    name, scorer, n = task
    frame = pd.read_parquet(HERE / f"lists/{name}_clean.parquet")
    m = {c: matrices(g, load_scores(name, scorer, c, mmap_mode="r"), n) for c, g in frame.groupby("set", sort=False)}
    assert all(np.isfinite(x[1]).all() for x in m.values()), "scores are older than the text table"
    total, a, b = search(m["ARTUR-dev"])
    errors = {c: choose(x, a, b) for c, x in m.items()}
    return n, dict(alpha=round(a, 3), beta=round(b, 3), dev_errors=total, errors=errors)


if __name__ == "__main__":
    name, scorers = sys.argv[1], sys.argv[2].split(",")
    words = pickle.load(open(HERE / "results/reference_words_all.pkl", "rb"))
    (HERE / "results/rescoring").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for scorer in scorers:
            result = dict(pool.map(run, [(name, scorer, n) for n in SIZES]))
            for n, r in result.items():
                wer = {c: 100 * e.sum() / words[c].sum() for c, e in r["errors"].items()}
                r["dev_wer"] = wer.pop("ARTUR-dev")
                r["test_wer"], r["mean_wer"] = wer, float(np.mean(list(wer.values())))
                print(f"{name} {scorer:22s} N={n:3d} alpha {r['alpha']:.2f} beta {r['beta']:.2f} dev {r['dev_wer']:.3f} | test mean "
                      f"{r['mean_wer']:.3f} | " + " ".join(f"{c} {v:.2f}" for c, v in wer.items()), flush=True)
            pickle.dump(result, open(HERE / f"results/rescoring/{name}__{scorer}.pkl", "wb"))
