"""Three analyses for the results section, all on finished outputs:
  oracle    WER of the best hypothesis in lists of N, per corpus: how far any choice from the list could get
  endings   substitutions in which only the end of the word differs, for the recogniser and after rescoring
  artur     WER by kind of speech in the ARTUR test set for the main methods
Writes results/tables/{oracle,endings,artur_kinds}.csv"""
import pickle
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from evaluate import TESTS, WORDS, refs
from make_lists import MANIFESTS
from tune import matrices

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results/tables"


def oracle(frame):
    rows = []
    for n in (5, 10, 50, 100):
        best = frame[(frame["rank"] < n)].groupby(["set", "utt"]).errors.min()
        rows.append(dict(N=n, **{c: 100 * best[c].sum() / WORDS[c].sum() for c in TESTS}))
    table = pd.DataFrame(rows)
    table["mean"] = table[TESTS].mean(axis=1)
    return table


def ending(a, b):
    """True if two words share their beginning (at least three letters and more than half of the longer word)."""
    same = 0
    for x, y in zip(a, b):
        if x != y:
            break
        same += 1
    longest = max(len(a), len(b))
    return same >= 3 and same > longest / 2 and longest - same <= 4


def kinds(reference, output):
    count = dict(ending=0, other_substitution=0, deletion=0, insertion=0)
    r, o = reference.split(), output.split()
    for op in Levenshtein.editops(r, o):
        if op.tag == "replace":
            count["ending" if ending(r[op.src_pos], o[op.dest_pos]) else "other_substitution"] += 1
        else:
            count["deletion" if op.tag == "delete" else "insertion"] += 1
    return count


def endings(frame, scorers=("SlovenianGPT", "GaMS-1B", "Gemma-3-27B")):
    texts = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"]
    first = frame[frame["rank"] == 0].sort_values(["set", "utt"])
    chosen = {"recogniser": {c: g.text_id.to_numpy() for c, g in first.groupby("set")}}
    for s in scorers:
        r = pickle.load(open(HERE / f"results/rescoring/plain__{s}.pkl", "rb"))[100]
        llm, chosen[s] = np.load(HERE / f"scores/{s}.npy", mmap_mode="r"), {}
        for c in TESTS:
            g = frame[frame["set"] == c]
            a, b, chars, errors = matrices(g, llm, 100)
            pick = (a + r["alpha"] * b + r["beta"] * chars).argmax(1)
            ids = np.zeros(a.shape, dtype=np.int64)
            ids[g.utt.to_numpy(), g["rank"].to_numpy()] = g.text_id
            chosen[s][c] = ids[np.arange(len(pick)), pick]
            assert errors[np.arange(len(pick)), pick].sum() == r["errors"][c].sum()
    rows = []
    for s, by_corpus in chosen.items():
        for c in TESTS:
            total = pd.DataFrame([kinds(x, y) for x, y in zip(refs(c), texts.take(by_corpus[c]).to_pylist(), strict=True)]).sum()
            rows.append(dict(system=s, corpus=c, words=int(WORDS[c].sum()), **total.to_dict()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    frame = pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "in", TESTS)])
    table = oracle(frame)
    table.to_csv(OUT / "oracle.csv", index=False)
    print(table.round(2).to_string(index=False), "\n")
    table = endings(frame)
    table.to_csv(OUT / "endings.csv", index=False)
    kinds_of = ["ending", "other_substitution", "deletion", "insertion"]
    per = table.assign(**{k: 100 * table[k] / table.words for k in kinds_of}).groupby("system", sort=False)[kinds_of].mean()
    per["WER"] = per.sum(axis=1)
    print(per.round(2).to_string())
    print((100 * (per / per.loc["recogniser"] - 1)).round(1).to_string())
