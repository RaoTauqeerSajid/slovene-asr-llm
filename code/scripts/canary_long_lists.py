"""Why does rescoring with the second recogniser get worse with more than ten hypotheses, although the best hypothesis of the list gets better?

For SlovenianGPT, for the length term alone and N = 10, 20, 40: substitutions, deletions and insertions of the chosen hypotheses, how many chosen hypotheses
repeat a word sequence (one to four words, three times in a row) that the first hypothesis does not repeat, their share of all errors, and the WER if such
hypotheses are taken out of the lists before the weights are chosen on the development set.
Usage: canary_long_lists.py        after canary_rescore.py; writes results/tables/canary_long_lists.csv"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from evaluate import TESTS, WORDS, refs
from tune import choose, matrices, search

HERE = Path(__file__).resolve().parents[1]
LOOP = re.compile(r"(?<!\S)(\S+(?: \S+){0,3}?)(?: \1){2}(?!\S)")

if __name__ == "__main__":
    f = pd.read_parquet(HERE / "lists/canary_clean.parquet")
    used = np.unique(f.text_id)
    texts = pd.Series(pq.read_table(HERE / "work/canary_texts.parquet", columns=["text"])["text"].take(used).to_pylist(), index=used)
    loops = texts.map(lambda x: LOOP.search(x) is not None)
    f["loop"] = f.text_id.map(loops).to_numpy()
    first = f[f["rank"] == 0].set_index(["set", "utt"]).loop
    f["loop"] &= ~first.reindex(pd.MultiIndex.from_frame(f[["set", "utt"]])).to_numpy().astype(bool)
    print(f"hypotheses with a repetition: {100 * f.loop.mean():.2f} %; by rank:", f.groupby(pd.cut(f["rank"], [-1, 9, 19, 39])).loop.mean().round(4).tolist())
    rows = []
    for scorer in ("SlovenianGPT", "length only"):
        llm = np.load(HERE / "scores/canary/SlovenianGPT.npy") if scorer != "length only" else np.zeros(f.text_id.max() + 1)
        for lists in ("all", "without repetitions"):
            for n in (10, 20, 40):
                g = f[f["rank"] < n]
                if lists != "all":
                    g = g[~g.loop]
                    g = g.assign(rank=g.groupby(["set", "utt"]).cumcount())
                m = {c: matrices(x, llm, n) for c, x in g.groupby("set", sort=False)}
                total, a, b = search(m["ARTUR-dev"], *([np.array([0.0])] if scorer == "length only" else []))
                row = dict(scorer=scorer, lists=lists, N=n, alpha=a, beta=b, dev=100 * total / WORDS["ARTUR-dev"].sum(), mean=np.mean([100 * choose(m[c], a, b).sum() / WORDS[c].sum() for c in TESTS]))
                t = g[g["set"].isin(TESTS)].copy()
                t["total"] = t.score + a * llm[t.text_id.to_numpy()] + b * t.chars
                p = t.loc[t.groupby(["set", "utt"]).total.idxmax()].sort_values(["set", "utt"])
                kinds = {c: np.zeros(3) for c in TESTS}
                for c, x in p.groupby("set"):
                    for r, h in zip(refs(c), x.text_id.map(texts)):
                        for op in Levenshtein.editops(r.split(), h.split()):
                            kinds[c][("replace", "delete", "insert").index(op.tag)] += 1
                row |= dict(zip(("substitutions", "deletions", "insertions"), np.mean([100 * kinds[c] / WORDS[c].sum() for c in TESTS], 0)))
                row |= dict(chosen_repetitions=int(p.loop.sum()), errors_of_repetitions=100 * p[p.loop].errors.sum() / p.errors.sum())
                rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/canary_long_lists.csv", index=False)
    print(t.round(3).to_string(index=False))
