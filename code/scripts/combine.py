"""Rescoring with an LLM and a word n-gram model at the same time: score = first pass + alpha LLM + gamma n-gram + beta characters.
The three weights are chosen on ARTUR dev (coarse grid, then two finer ones around each of its eight best points; the last has the steps of tune.py, 0.02 and 0.04). The points
of all grids have whole numbers of these steps; of several points with the same number of errors, the one with the smallest alpha, gamma and beta (in this order) is taken. The weights are applied unchanged to the test sets. The first pass is
the plain search or another family of lists (words: search with the word 4-gram model, whose share of the score is taken out again, so that its
weight is chosen here together with the others).
Usage: combine.py <llm> <n-gram scorer> [<lists> [<N>]]        writes results/rescoring_combined/[<lists>__]<llm>+<n-gram>.pkl, or results/rescoring_combined_n<N>/ for shorter lists (N = 100 is the default),
or results/rescoring_combined_no_penalty/ for the lists words_no_penalty"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from tune import load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
WORDS = pickle.load(open(HERE / "results/reference_words_all.pkl", "rb"))
LLM, NGRAM = sys.argv[1:3]
LISTS = sys.argv[3] if len(sys.argv) > 3 else "plain"
N = int(sys.argv[4]) if len(sys.argv) > 4 else 100
STARTS = 8  # the eight best points of the coarse grid are refined, because the grid has several nearly equal valleys


def load(corpus):
    f = pd.read_parquet(HERE / f"lists/{LISTS}_clean.parquet", filters=[("set", "==", corpus)])
    if "first_pass" in f:
        f = f.assign(score=f.first_pass)
    first, a, chars, errors = matrices(f, load_scores(LISTS, LLM, corpus, mmap_mode="r"), N)
    _, b, _, _ = matrices(f, load_scores(LISTS, NGRAM, corpus, mmap_mode="r"), N)
    return [x.astype(np.float32) for x in (first, a, b, chars)] + [errors]


_dev = []


def weight(i, j, k):
    """alpha, gamma and beta from their numbers of steps"""
    return round(0.02 * i, 2), round(0.02 * j, 2), round(0.04 * k, 2)


def part(task):
    """The best points of a grid: [(errors, steps of alpha, gamma, beta)], at most STARTS"""
    if not _dev:
        _dev.extend(load("ARTUR-dev"))  # once per process
    alphas, gammas, betas = task  # in steps of 0.02, 0.02 and 0.04
    first, a, b, chars, errors = _dev
    rows, found = np.arange(len(first)), []
    for i in alphas:
        for j in gammas:
            x, y, _ = weight(i, j, 0)
            base = first + np.float32(x) * a + np.float32(y) * b
            for k in betas:
                found.append((int(errors[rows, (base + np.float32(weight(0, 0, k)[2]) * chars).argmax(1)].sum()), int(i), int(j), int(k)))
    return sorted(found)[:STARTS]


def refine(best):
    """Two finer grids around one starting point; the last one has the steps of tune.py, 0.02 and 0.04"""
    for step in (2, 1):
        around = lambda v: [v + d * step for d in range(-2, 3)]  # noqa: E731
        best = min([best, *part(([v for v in around(best[1]) if v >= 0], [v for v in around(best[2]) if v >= 0], around(best[3])))])
    return best


def test(task):
    corpus, x, y, z = task
    first, a, b, chars, errors = load(corpus)
    return corpus, errors[np.arange(len(first)), (first + x * a + y * b + z * chars).argmax(1)]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        coarse = sorted(p for found in pool.map(part, [(range(5 * i, 61, 20), range(0, 61, 5), range(-5, 41, 5)) for i in range(4)]) for p in found)
        best = min(pool.map(refine, coarse[:STARTS]))
        best = (best[0], *weight(*best[1:]))
        errors = dict(pool.map(test, [(c, *best[1:]) for c in WORDS]))
    wer = {c: 100 * e.sum() / WORDS[c].sum() for c, e in errors.items()}
    dev = wer.pop("ARTUR-dev")
    out = HERE / ("results/rescoring_combined" + ("" if N == 100 else f"_n{N}") + ("_no_penalty" if LISTS.endswith("_no_penalty") else ""))  # evaluate.py reads the first folder only
    out.mkdir(exist_ok=True)
    pickle.dump(dict(alpha=best[1], gamma=best[2], beta=best[3], dev_wer=dev, errors=errors, test_wer=wer, mean_wer=float(np.mean(list(wer.values())))), open(out / f"{'' if LISTS == 'plain' else LISTS.replace('_no_penalty', '') + '__'}{LLM}+{NGRAM}.pkl", "wb"))
    print(f"{LLM} + {NGRAM}: alpha {best[1]:.2f} gamma {best[2]:.2f} beta {best[3]:.2f} dev {dev:.3f} | mean {np.mean(list(wer.values())):.3f} | " + " ".join(f"{c} {v:.2f}" for c, v in wer.items()))
