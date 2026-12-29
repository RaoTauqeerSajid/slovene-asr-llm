"""Does the early stop of the beam search change the results? The plain search was repeated with it (lists/plain_stop, beam_decode.py) and the
hypotheses without an LLM score were scored (scores/stop). Compares the lists and the WER, alone and after rescoring with the weights in use.
Usage: early_stop.py        needs work/plain_stop.parquet and work/stop_missing.parquet (work/stop_lists.py); writes results/tables/early_stop.csv"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS
from tune import choose, matrices

HERE = Path(__file__).resolve().parents[1]
new, old = pd.read_parquet(HERE / "work/plain_stop.parquet"), pd.read_parquet(HERE / "lists/plain_clean.parquet")
missing = {t: i for i, t in enumerate(pd.read_parquet(HERE / "work/stop_missing.parquet").text)}
gap = new.text_id < 0
rows = []
for c in TESTS:
    a, b = old[old["set"] == c], new[new["set"] == c]
    rows.append(dict(corpus=c, system="recogniser", before=100 * a[a["rank"] == 0].errors.sum() / WORDS[c].sum(), after=100 * b[b["rank"] == 0].errors.sum() / WORDS[c].sum(),
                     same_first=100 * np.mean(a[a["rank"] == 0].sort_values("utt").text_id.to_numpy() == b[b["rank"] == 0].sort_values("utt").text_id.to_numpy()),
                     same_entries=100 * len(set(zip(a.utt, a.text_id)) & set(zip(b.utt, b.text_id))) / len(a)))
for s in ("SlovenianGPT", "GaMS-1B"):
    known, extra = np.load(HERE / f"scores/{s}.npy", mmap_mode="r"), np.load(HERE / f"scores/stop/{s}.npy")
    r = pickle.load(open(HERE / f"results/rescoring/plain__{s}.pkl", "rb"))[100]
    score = np.empty(len(new))
    score[~gap] = known[new.text_id[~gap].to_numpy()]
    score[gap] = extra[[missing[t] for t in new.text[gap]]]
    frame = new.assign(text_id=np.arange(len(new)))
    for c in TESTS:
        e = choose(matrices(frame[frame["set"] == c], score, 100), r["alpha"], r["beta"])
        rows.append(dict(corpus=c, system=s, before=100 * r["errors"][c].sum() / WORDS[c].sum(), after=100 * e.sum() / WORDS[c].sum(), same_errors=100 * np.mean(e == r["errors"][c])))
t = pd.DataFrame(rows)
t["change"] = t.after - t.before
t.to_csv(HERE / "results/tables/early_stop.csv", index=False)
print(t.round(3).to_string(index=False))
print(t.groupby("system")[["before", "after", "change", "same_first", "same_entries"]].mean().round(4).to_string(), "\nlargest change of a test set", t.change.abs().max().round(4))
