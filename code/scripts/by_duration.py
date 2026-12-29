"""Errors by length of the utterance (more than the lower and at most the upper limit of a band) for the recogniser, causal rescoring, mapping and the speech-augmented LLM (configurations chosen on dev).
WER of all words together per band; for the recogniser and the speech-augmented LLM also substitutions, deletions and insertions, the share of the
additional errors per band, and the share of outputs that are much shorter than the reference.
Usage: by_duration.py        writes results/tables/{by_duration,by_duration_errors,by_second}.csv"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from evaluate import TESTS, WORDS, guard, refs, ten_best
from make_lists import DATA, MANIFESTS
from scoring import clean_prompted

HERE = Path(__file__).resolve().parents[1]
chosen = {c["method"]: c for c in pickle.load(open(HERE / "results/tables/chosen.pkl", "rb"))}
seconds = {c: np.array([float(json.loads(line)["duration"]) for line in open(MANIFESTS[c], encoding="utf-8")]) for c in TESTS}
print("share over 15 s / 17 s in %", {c: (round(100 * float((s > 15).mean()), 1), round(100 * float((s > 17).mean()), 1)) for c, s in seconds.items()})
rows = []
for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 17), (17, 100), (0, 15), (15, 100)):
    for corpus in (*TESTS, "all"):
        keys = TESTS if corpus == "all" else [corpus]
        mask = {c: (seconds[c] > lo) & (seconds[c] <= hi) for c in keys}
        words = sum(WORDS[c][mask[c]].sum() for c in keys)
        if words > 1000:
            rows.append(dict(corpus=corpus, seconds=f"{lo}-{hi}", utterances=int(sum(m.sum() for m in mask.values())), words=int(words),
                             **{m: 100 * sum(chosen[m]["errors"][c][mask[c]].sum() for c in keys) / words for m in ("ASR alone", "Causal rescoring", "H2T mapping", "SALM")}))
    if (lo, hi) == (0, 15):
        mean = {m: np.mean([100 * chosen[m]["errors"][c][seconds[c] <= 15].sum() / WORDS[c][seconds[c] <= 15].sum() for c in TESTS]) for m in ("ASR alone", "Causal rescoring", "H2T mapping", "SALM")}
        rows.append(dict(corpus="mean of the test sets", seconds="0-15", **mean))
table = pd.DataFrame(rows)
table["SALM / ASR"] = table["SALM"] / table["ASR alone"]
table.to_csv(HERE / "results/tables/by_duration.csv", index=False)
print(table[table.corpus.isin(["all", "mean of the test sets"])].round(2).to_string(index=False))

# seconds in steps of one, with the share of the training utterances of the speech-augmented LLM
trained = np.array([json.loads(line)["duration"] for line in open(DATA / "artur/v1.0/nemo/clean/train.nemo", encoding="utf-8")])
fine = []
for a in range(8, 21):
    mask = {c: (seconds[c] >= a) & (seconds[c] < a + 1) for c in TESTS}
    words = sum(WORDS[c][mask[c]].sum() for c in TESTS)
    fine.append(dict(seconds=a, words=int(words), training_share=100 * np.mean((trained >= a) & (trained < a + 1)), training_longer=100 * np.mean(trained > a), **{m: 100 * sum(chosen[m]["errors"][c][mask[c]].sum() for c in TESTS) / words for m in ("ASR alone", "SALM")}))
pd.DataFrame(fine).to_csv(HERE / "results/tables/by_second.csv", index=False)
print(pd.DataFrame(fine).round(2).to_string(index=False))

folder, ten = HERE / "results/salm_test" / chosen["SALM"]["label"], ten_best()
out = []
for lo, hi in ((0, 5), (5, 10), (10, 15), (15, 17), (17, 100)):
    k = {s: np.zeros(3, int) for s in ("recogniser", "speech LLM")}
    short, long, words, count = dict.fromkeys(k, 0), 0, 0, 0
    for c in TESTS:
        text = guard(c, [clean_prompted(t) for t in pd.read_parquet(folder / f"{c}.parquet").sort_values("utt").text])[0]
        for u in np.flatnonzero((seconds[c] > lo) & (seconds[c] <= hi)):
            r = refs(c)[u].split()
            words, count, long = words + len(r), count + 1, long + (len(r) >= 8)
            for s, h in (("recogniser", ten[c][u][0].split()), ("speech LLM", text[u].split())):
                tags = [o.tag for o in Levenshtein.editops(r, h)]
                k[s] += [tags.count("replace"), tags.count("delete"), tags.count("insert")]
                short[s] += len(r) >= 8 and len(h) < 0.6 * len(r)
    for s, v in k.items():
        out.append(dict(seconds=f"{lo}-{hi}", system=s, utterances=count, words=words, substitutions=100 * v[0] / words, deletions=100 * v[1] / words, insertions=100 * v[2] / words, wer=100 * v.sum() / words, errors=int(v.sum()), much_too_short=100 * short[s] / max(1, long)))
e = pd.DataFrame(out)
extra = e[e.system == "speech LLM"].errors.to_numpy() - e[e.system == "recogniser"].errors.to_numpy()
e.loc[e.system == "speech LLM", "share_of_additional_errors"] = 100 * extra / extra.sum()
e["share_of_words"] = 100 * e.words / (e.words.sum() / 2)
e.to_csv(HERE / "results/tables/by_duration_errors.csv", index=False)
print(e.round(2).to_string(index=False))
