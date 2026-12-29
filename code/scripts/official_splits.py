"""The main systems on the official test splits of Common Voice, FLEURS and VoxPopuli instead of all utterances of these corpora (Section 3.9).
ARTUR has its test split anyway; Gos VideoLectures and Sofes are not split.
Usage: official_splits.py        after evaluate.py; writes results/tables/official_splits.csv"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, bootstrap, interval
from public_asr import official_test

HERE = Path(__file__).resolve().parents[1]
chosen = pickle.load(open(HERE / "results/tables/chosen.pkl", "rb"))
keep = {c: official_test(c) if c in ("CV", "FLEURS", "VoxPopuli") else np.ones(len(WORDS[c]), bool) for c in TESTS}
draws = bootstrap(chosen, keep=keep)
first = [c["method"] for c in chosen].index("ASR alone")
rows = []
for i, c in enumerate(chosen):
    w = {k: 100 * c["errors"][k][m].sum() / WORDS[k][m].sum() for k, m in keep.items()}
    lo, hi = interval(draws[i] - draws[first])
    rows.append(dict(method=c["method"], configuration=c["label"], **w, mean=np.mean(list(w.values())), mean_all_utterances=c["mean"], difference_to_recogniser=np.mean(list(w.values())) - np.nan, low=lo, high=hi))
t = pd.DataFrame(rows)
t["difference_to_recogniser"] = t["mean"] - t["mean"][first]
t["reduction"] = -100 * t.difference_to_recogniser / t["mean"][first]
t["reduction_all_utterances"] = 100 * (1 - t.mean_all_utterances / t.mean_all_utterances[first])
t.to_csv(HERE / "results/tables/official_splits.csv", index=False)
print({k: int(m.sum()) for k, m in keep.items()})
print(t.drop(columns="configuration").round(2).to_string(index=False))
