"""The speech-augmented LLM on recordings of more than 15 s: whole, and cut into pieces of about 15 s or less (cut_long.py), against the recogniser.
The safety rule (evaluate.guard) is applied to whole and to joined transcripts.
Usage: salm_pieces.py <variant>        after salm_test.py; writes results/tables/salm_pieces.csv"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from evaluate import TESTS, WORDS, first_pass, guard, refs, ten_best
from scoring import clean_prompted, word_errors

HERE = Path(__file__).resolve().parents[1]
folder = HERE / "results/salm_test" / sys.argv[1]
pieces = pd.read_parquet(folder / "pieces.parquet")
asr, first = first_pass("plain", "", "")["errors"], ten_best()


def kinds(reference, output):
    ops = [o.tag for o in Levenshtein.editops(reference.split(), output.split())]
    return np.array([ops.count("replace"), ops.count("delete"), ops.count("insert")])


def rule(corpus, utterances, texts):
    """The safety rule for some utterances of a test set; the others are filled with empty texts."""
    full = [""] * len(refs(corpus))
    for u, t in zip(utterances, texts):
        full[u] = clean_prompted(t)
    full, broken = guard(corpus, full)
    replaced[corpus] = replaced.get(corpus, 0) + int(broken.sum())
    return [full[u] for u in utterances]


rows, total, replaced, joined = [], {}, {}, {}
for c in TESTS:
    p = pieces[pieces["set"] == c]
    if p.empty:  # no recording of more than 15 s
        if (folder / f"{c}.parquet").exists():
            w = pd.read_parquet(folder / f"{c}.parquet").sort_values("utt").text
            value = 100 * sum(word_errors(a, b) for a, b in zip(refs(c), rule(c, range(len(w)), w))) / WORDS[c].sum()
            joined[c] = np.array([word_errors(a, b) for a, b in zip(refs(c), rule(c, range(len(w)), w))])
            rows += [dict(corpus=c, system=s, wer=value) for s in ("full test set, whole", "full test set, pieces")]
        continue
    r = [refs(c)[u] for u in p.utt]
    systems = {"recogniser": [first[c][u][0] for u in p.utt], "pieces": rule(c, p.utt, p.text)}
    if (folder / f"{c}.parquet").exists():
        whole = pd.read_parquet(folder / f"{c}.parquet").set_index("utt").text
        systems["whole"] = rule(c, p.utt, [whole[u] for u in p.utt])
    words = sum(len(x.split()) for x in r)
    for name, out in systems.items():
        k = sum(kinds(a, b) for a, b in zip(r, out))
        total[name] = total.get(name, 0) + np.array([*k, words, len(p)])
        rows.append(dict(corpus=c, system=name, utterances=len(p), words=words, wer=100 * k.sum() / words, substitutions=100 * k[0] / words, deletions=100 * k[1] / words, insertions=100 * k[2] / words))
    # whole test set, with the pieces in place of the long recordings
    if "whole" in systems:
        w = pd.read_parquet(folder / f"{c}.parquet").sort_values("utt").text
        e = np.array([word_errors(a, b) for a, b in zip(refs(c), rule(c, range(len(w)), w))])
        before = 100 * e.sum() / WORDS[c].sum()
        e[p.utt.to_numpy()] = [word_errors(a, b) for a, b in zip(r, systems["pieces"])]
        joined[c] = e
        rows.append(dict(corpus=c, system="full test set, whole", wer=before))
        rows.append(dict(corpus=c, system="full test set, pieces", wer=100 * e.sum() / WORDS[c].sum()))
for name, k in total.items():
    rows.append(dict(corpus="all", system=name, utterances=int(k[4]), words=int(k[3]), wer=100 * k[:3].sum() / k[3], substitutions=100 * k[0] / k[3], deletions=100 * k[1] / k[3], insertions=100 * k[2] / k[3]))
t = pd.DataFrame(rows)
for s in ("full test set, whole", "full test set, pieces"):
    if (t.system == s).sum() == len(TESTS):
        t = pd.concat([t, pd.DataFrame([dict(corpus="mean", system=s, wer=t[t.system == s].wer.mean())])])
t.to_csv(HERE / "results/tables/salm_pieces.csv", index=False)
if len(joined) == len(TESTS):  # errors per utterance with the pieces, for compare.py
    pickle.dump(joined, open(HERE / "results/salm_pieces_errors.pkl", "wb"))
print(t.round(2).to_string(index=False))
print("answers replaced by the safety rule, whole and in pieces together:", replaced)
