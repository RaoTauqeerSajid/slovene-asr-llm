"""What the N-best lists allow without a language model: WER of the first hypothesis, WER if only a length term is added to the first-pass score
(alpha = 0, beta chosen on ARTUR dev for every list length), and the best possible WER (the hypothesis with the fewest errors is always taken).
Usage: list_limits.py        writes results/tables/list_limits.csv and results/length_only.pkl (errors per utterance: {(lists, N): {corpus: errors}})"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS

HERE = Path(__file__).resolve().parents[1]
SIZES = (1, 5, 10, 50, 100)
SETS = ("ARTUR-dev", *TESTS)


def one(name):
    f = pd.read_parquet(HERE / f"lists/{name}_clean.parquet", columns=["set", "utt", "rank", "score", "chars", "errors"], filters=[("rank", "<", max(SIZES))])
    rows, kept = [], {}
    tables = {c: tuple(g.pivot(index="utt", columns="rank", values=v).reindex(columns=range(max(SIZES))).to_numpy() for v in ("score", "chars", "errors")) for c, g in f.groupby("set")}
    for n in SIZES:
        cut = {c: (np.nan_to_num(s[:, :n], nan=-np.inf), np.nan_to_num(k[:, :n]), np.nan_to_num(e[:, :n], nan=1e6).astype(np.int64)) for c, (s, k, e) in tables.items()}
        errors = lambda c, b: np.take_along_axis(cut[c][2], (cut[c][0] + b * cut[c][1]).argmax(1)[:, None], 1)[:, 0]  # noqa: E731
        grid = np.round(np.arange(-1, 3.01, 0.04), 2)
        beta = min(grid, key=lambda b: (errors("ARTUR-dev", b).sum(), abs(b))) if n > 1 else 0.0
        kept[name, n] = {c: errors(c, beta) for c in SETS}
        for kind, value in (("first hypothesis", lambda c: cut[c][2][:, 0]), ("length term only", lambda c: kept[name, n][c]), ("best possible", lambda c: cut[c][2].min(1))):
            wer = {c: 100 * value(c).sum() / WORDS[c].sum() for c in SETS}
            rows.append(dict(lists=name, N=n, kind=kind, beta=beta if kind == "length term only" else np.nan, dev=wer.pop("ARTUR-dev"), **wer, mean=np.mean(list(wer.values()))))
    return rows, kept


if __name__ == "__main__":
    names = [n for n in ("plain", "4gram", "words") if (HERE / f"lists/{n}_clean.parquet").exists()]
    with ProcessPoolExecutor(3) as pool:
        parts = list(pool.map(one, names))
    pickle.dump({k: v for _, kept in parts for k, v in kept.items()}, open(HERE / "results/length_only.pkl", "wb"))
    t = pd.DataFrame([r for rows, _ in parts for r in rows])
    t.to_csv(HERE / "results/tables/list_limits.csv", index=False)
    print(t[(t.kind != "first hypothesis") | (t.N == 1)].round(3).to_string(index=False))
