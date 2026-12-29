"""Weights chosen on the development sentences that were not found in the searched texts give a higher WER than those of the whole set. Is the missing overlap the reason, or
only the size and the kind of this subset? Compared for SlovenianGPT (plain lists, N = 100, grid of tune.py): the sentences that were not found; 1,000 random subsets with
the same number of utterances from the whole set; 1,000 from the sentences that were found (at least in part), with the same number of utterances for every kind of speech and
range of length; 1,000 draws with replacement from the sentences that were not found.
Usage: dev_overlap.py        after overlap_groups.py; writes results/tables/dev_overlap.csv"""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS
from make_lists import MANIFESTS
from tune import ALPHAS, BETAS, load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
G = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
DEV, DRAWS, PARTS = "ARTUR-dev", 1000, 4


def errors(task):
    corpus, k = task
    frame = pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "==", corpus)])
    first, second, chars, e = [x.astype(np.float32) if x.dtype != np.int32 else x for x in matrices(frame, load_scores("plain", "SlovenianGPT", corpus, mmap_mode="r"), 100)]
    rows, clean, out = np.arange(len(first)), np.array(G[corpus]) == "clean", []
    for a in ALPHAS[k::PARTS]:
        base = first + np.float32(a) * second
        for b in BETAS:
            x = e[rows, (base + np.float32(b) * chars).argmax(1)]
            out.append(x.astype(np.int16) if corpus == DEV else (100 * x.sum() / WORDS[corpus].sum(), 100 * x[clean].sum() / WORDS[corpus][clean].sum()))
    return corpus, k, np.array(out).reshape(len(ALPHAS[k::PARTS]), len(BETAS), -1), e[:, 0]


if __name__ == "__main__":
    grid, first = {}, None
    with ProcessPoolExecutor(4) as pool:
        for corpus, k, x, e in pool.map(errors, [(c, k) for c in (DEV, *TESTS) for k in range(PARTS)]):
            grid.setdefault(corpus, np.empty((len(ALPHAS), *x.shape[1:]), x.dtype))[k::PARTS] = x
            first = e if corpus == DEV else first
    dev, test = grid[DEV].reshape(-1, len(first)).astype(np.int32), np.mean([grid[c] for c in TESTS], 0).reshape(-1, 2)
    group, words = np.array(G[DEV]), WORDS[DEV]
    entries = [json.loads(line) for line in open(MANIFESTS[DEV], encoding="utf-8")]
    kind = np.array([x["audio_filepath"].split("/Artur-")[1][0] for x in entries])
    seconds = np.array([x["duration"] for x in entries])
    clean, found = np.flatnonzero(group == "clean"), np.isin(group, ["verbatim", "partial"])
    cell = np.char.add(kind, np.digitize(words, [8, 13, 21, 31]).astype(str))
    need = dict(zip(*np.unique(cell[clean], return_counts=True)))
    pools = {c: np.flatnonzero(found & (cell == c)) for c in need}
    assert all(len(pools[c]) >= n for c, n in need.items())
    rng = np.random.default_rng(0)

    def row(name, picks):
        out = []
        for p in picks:
            i = dev[:, p].sum(1).argmin()  # of several best points the one with the smallest alpha, then beta
            out.append((ALPHAS[i // len(BETAS)], BETAS[i % len(BETAS)], *test[i], len(p), words[p].sum(), seconds[p].sum() / 60, 100 * first[p].sum() / words[p].sum(), 100 * np.mean(kind[p] == "P")))
        t = pd.DataFrame(out, columns=["alpha", "beta", "all_mean", "clean_mean", "utterances", "words", "minutes", "dev_first", "parliament"])
        return dict(sample=name, draws=len(t)) | t.mean().to_dict() | {f"{c}_{q}": np.percentile(t[c], v) for c in ("alpha", "all_mean", "clean_mean") for q, v in (("low", 5), ("high", 95))}

    t = pd.DataFrame([row("whole set", [np.arange(len(words))]), row("not found", [clean]),
                      row("random", [rng.choice(len(words), len(clean), replace=False) for _ in range(DRAWS)]),
                      row("found, same kind and length", [np.concatenate([rng.choice(pools[c], n, replace=False) for c, n in need.items()]) for _ in range(DRAWS)]),
                      row("not found, drawn again", [rng.choice(clean, len(clean)) for _ in range(DRAWS)])])
    t.to_csv(HERE / "results/tables/dev_overlap.csv", index=False)
    print(t.round(3).T.to_string())
