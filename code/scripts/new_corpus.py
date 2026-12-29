"""Final test on ROG-dialog 2.0, a corpus that no earlier step of the study had used. Everything is applied as it was chosen for the paper; the plan was written before the first
result (final_test/PLAN.md). The programs ran in a folder of their own (work/round4/rogroot) with the weights of work/round4/frozen_weights.json.
Usage: new_corpus.py        writes results/tables/{new_corpus,new_corpus_pairs}.csv and results/new_corpus_errors.pkl (100,000 draws of whole conversations)"""
import hashlib
import itertools
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from compare import ADAPTED, FINALGENERAL as GENERAL, PARENTS
from scoring import clean, clean_prompted, map_selection, unbroken, word_errors
from tune import matrices
from rapidfuzz.distance import Levenshtein

HERE = Path(__file__).resolve().parents[1]
ROOT, T = HERE / "work/round4/rogroot", HERE / "results/tables"
DRAWS = 100_000
frozen = (HERE / "work/round4/frozen_weights.json").read_text()
plan = (HERE / "final_test/PLAN.md").read_text()
assert hashlib.sha256(frozen.encode()).hexdigest() in plan and hashlib.sha256((ROOT / "data/rog.nemo").read_bytes()).hexdigest() in plan, "not the frozen weights or data"
W = json.loads(frozen)
entries = [json.loads(line) for line in open(ROOT / "data/rog.nemo", encoding="utf-8")]
refs = [clean(e["text"]) for e in entries]
words = np.array([len(r.split()) for r in refs])
texts = np.array(pd.read_parquet(ROOT / "work/texts.parquet").text.tolist(), dtype=object)
lists = {k: pd.read_parquet(ROOT / f"lists/{k}_clean.parquet").sort_values(["utt", "rank"]) for k in ("plain", "4gram", "words", "words_no_penalty")}
score = lambda s, k="plain": np.load(ROOT / (f"scores/{k}/{s}.npy" if s == "Words-all" and k != "plain" else f"scores/{s}.npy"))  # noqa: E731
raw = {}  # errors without the rule for broken answers (added later, not part of the plan)
errors, output = {}, {}  # output: transcripts of the leading systems, for the kinds of errors (added after the first result, not part of the plan)
HESITATION = re.compile(r"e{2,}m*|m{2,}|a{2,}|h?m")  # eee, eem, mmm, aaa, hm


def first(k, label):
    best = lists[k][lists[k]["rank"] == 0]
    output[label] = texts[best.text_id.to_numpy()]
    return best.errors.to_numpy()


def rescore(k, scorer, n, alpha, beta, gamma=None, label=None):
    f = lists[k].assign(score=lists[k].first_pass) if gamma is not None else lists[k]
    values = score(scorer)
    values = values if len(values) == len(texts) else np.r_[values, np.full(len(texts) - len(values), np.nan)]  # only SlovenianGPT scored the lists of the fusions
    a, b, chars, e = matrices(f, values, n)
    total = a + alpha * b + beta * chars
    if gamma is not None:
        total = total + gamma * matrices(f, score("Words-all", k), n)[1]
    used = np.isfinite(a)
    assert np.isfinite(total[used]).all(), (k, scorer)
    best = np.where(used, total, -np.inf).argmax(1)
    if label:
        ids = lists[k].set_index(["utt", "rank"]).text_id
        output[label] = texts[ids.loc[list(enumerate(best))].to_numpy()]
    return e[np.arange(len(e)), best]


ten = {k: [texts[g.text_id.to_numpy()].tolist() for _, g in lists[k][lists[k]["rank"] < 10].groupby("utt")] for k in ("plain", "words")}


def written(file, k="plain", selection=False, label=None, key=None, kinds=None):
    f = pd.read_parquet(file).sort_values("utt")
    answers = (f.answer if "answer" in f else f.text).tolist()
    assert len(answers) == len(refs)
    out = [map_selection(a, x) if selection else unbroken(clean_prompted(a), x) for a, x in zip(answers, ten[k])]
    if label or kinds:
        output[label or kinds] = out
    if key or label:
        raw[key or label] = np.array([word_errors(r, clean_prompted(a)) for r, a in zip(refs, answers)])
    return np.array([word_errors(r, o) for r, o in zip(refs, out)]), 0 if selection else sum(clean_prompted(a) != o for a, o in zip(answers, out))


errors["recogniser"], errors["greedy"] = first("plain", "recogniser"), pd.read_parquet(ROOT / "lists/greedy.parquet").sort_values("utt").errors.to_numpy()
output["greedy"] = pd.read_parquet(ROOT / "lists/greedy.parquet").sort_values("utt").text.tolist()
errors["subword fusion"], errors["word fusion"], errors["word fusion, without penalty"] = first("4gram", "subword fusion"), first("words", "word fusion"), first("words_no_penalty", "word fusion, without penalty")
for s in ("Words-all", "SloBERTa", *ADAPTED, *GENERAL):
    errors[s] = rescore("plain", s, 100, *W["rescoring"][s]["100"], label=s)
errors["SlovenianGPT, N=10"] = rescore("plain", "SlovenianGPT", 10, *W["rescoring"]["SlovenianGPT"]["10"], label="SlovenianGPT, N=10")
for label, k, folder, n in (("word fusion + SlovenianGPT", "words", "rescoring_combined", 100), ("word fusion + SlovenianGPT, N=10", "words", "rescoring_combined_n10", 10), ("word fusion, without penalty + SlovenianGPT", "words_no_penalty", "rescoring_combined_no_penalty", 100)):
    a, g, b = W["combined"][f"{folder}|SlovenianGPT"]
    errors[label] = rescore(k, "SlovenianGPT", n, a, b, g, label)
chosen = {c["method"]: c["label"] for c in pickle.load(open(T / "chosen.pkl", "rb"))}
main = pd.read_csv(T / "main_table.csv").set_index("method").configuration
replaced = {}
model = lambda label: label.split(", ")[0]  # noqa: E731
kind = lambda label: label.split(", ")[1]  # noqa: E731
errors["correction"], replaced["correction"] = written(ROOT / f"results/prompting_plain/{model(chosen['GEC prompting'])}/{kind(chosen['GEC prompting'])}_n10_ROG.parquet", key="correction", kinds="correction")
errors["selection"], _ = written(ROOT / f"results/prompting_plain/{model(chosen['Hypothesis selection'])}/{kind(chosen['Hypothesis selection'])}_n10_ROG.parquet", selection=True, kinds="selection")
for k, tail in (("plain", ""), ("words", " after word fusion")):
    for m in ("sloveniangpt-whisper-ctc-h2t-128-64", "sloveniangpt-ctc-h2t-128-64", "gams-9b-whisper-ctc-h2t", "gams-9b-ctc-h2t-128-64"):
        errors[f"{m}{tail}"], replaced[f"{m}{tail}"] = written(ROOT / f"results/prompting_{k}/{m}/h2t_n10_ROG.parquet", k, label=f"{m}{tail}")
for new, old in (("mapping", model(chosen["H2T mapping"])), ("word fusion > mapping", model(main["ASR + word 4-gram + mapping"]) + " after word fusion")):
    errors[new], output[new], replaced[new], raw[new] = errors[old], output[old], replaced[old], raw[old]
errors["speech"], replaced["speech"] = written(ROOT / f"results/salm_test/{chosen['SALM']}/ROG.parquet", key="speech", kinds="speech")

group = pd.factorize(pd.Series([e["conversation"] for e in entries]))[0]
k = group.max() + 1
draw = np.random.default_rng([0, 6]).multinomial(k, np.full(k, 1 / k), size=DRAWS)
total = draw @ np.bincount(group, words, k)
wer = {s: 100 * e.sum() / words.sum() for s, e in errors.items()}
draws = {s: 100 * (draw @ np.bincount(group, e, k)) / total for s, e in errors.items()}
PAIRS = [(s, "recogniser") for s in ("subword fusion", "word fusion", "word fusion, without penalty", "Words-all", "SlovenianGPT", "correction", "selection", "mapping", "speech", "word fusion + SlovenianGPT", "word fusion + SlovenianGPT, N=10", "word fusion, without penalty + SlovenianGPT", "word fusion > mapping")]
PAIRS += [("SlovenianGPT", "word fusion"), ("word fusion + SlovenianGPT", "word fusion"), ("word fusion + SlovenianGPT", "SlovenianGPT"), *PARENTS.items(), ("GaMS-2B", "Gemma-2-27B")]
PAIRS += [(f, g) for f in ("word fusion", "word fusion, without penalty") for g in GENERAL] + [("word fusion", "word fusion, without penalty"), ("word fusion + SlovenianGPT", "word fusion, without penalty + SlovenianGPT")]
PAIRS += [("word fusion > mapping", "word fusion + SlovenianGPT"), ("word fusion > mapping", "word fusion + SlovenianGPT, N=10")]
rows = []
for a, b in PAIRS:
    d = draws[a] - draws[b]
    rows.append(dict(system=a, against=b, wer=wer[a], wer_against=wer[b], difference=wer[a] - wer[b], low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), p=min(1, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (DRAWS + 1))))
# not planned: the 4-gram model as a rescorer against the general LLMs and the fusions (added after the first result; no correction)
extra = [dict(system="Words-all", against=b, difference=wer["Words-all"] - wer[b], low=np.percentile(draws["Words-all"] - draws[b], 2.5), high=np.percentile(draws["Words-all"] - draws[b], 97.5)) for b in (*GENERAL, "word fusion", "subword fusion", "SlovenianGPT")]
pd.DataFrame(extra).to_csv(T / "new_corpus_extra.csv", index=False)
t = pd.DataFrame(rows)
order = np.argsort(t.p.to_numpy(), kind="stable")
t.loc[order, "holm"] = np.minimum(1, np.maximum.accumulate(t.p.to_numpy()[order] * (len(t) - np.arange(len(t)))))
# Exact test, added later and not part of the plan: in every conversation, the two systems can be exchanged (all 2^12 = 4,096 ways); share of the ways with a difference at least as large
signs = np.array(list(itertools.product((-1, 1), repeat=k)))
for i, r in t.iterrows():
    d = np.bincount(group, errors[r.system] - errors[r.against], k).astype(np.int64)
    t.loc[i, "p_exact"] = (np.abs(signs @ d) >= abs(d.sum())).mean()
order = np.argsort(t.p_exact.to_numpy(), kind="stable")
t.loc[order, "holm_exact"] = np.minimum(1, np.maximum.accumulate(t.p_exact.to_numpy()[order] * (len(t) - np.arange(len(t)))))
# intervals from a t distribution with 11 degrees of freedom instead of the bootstrap (added later)
from scipy.stats import t as student  # noqa: E402

W = np.bincount(group, words, k)
for i, r in t.iterrows():
    d = np.bincount(group, errors[r.system] - errors[r.against], k)
    u = d - d.sum() / W.sum() * W
    half = student.ppf(0.975, k - 1) * 100 * np.sqrt(k / (k - 1) * (u**2).sum()) / W.sum()
    t.loc[i, "low_t"], t.loc[i, "high_t"] = r.difference - half, r.difference + half
t["different_bootstrap"], t["different_exact"] = t.holm < 0.05, t.holm_exact < 0.05
t["different"] = t.different_bootstrap & t.different_exact  # the paper calls a difference significant only if both tests agree
t.to_csv(T / "new_corpus_pairs.csv", index=False)
rows = [dict(system=s, wer=wer[s], low=np.percentile(draws[s], 2.5), high=np.percentile(draws[s], 97.5), change=100 * (wer[s] / wer["recogniser"] - 1), replaced=replaced.get(s, np.nan), wer_without_rule=100 * raw[s].sum() / words.sum() if s in raw else np.nan, **{c: 100 * e[group == i].sum() / words[group == i].sum() for i, c in enumerate(pd.unique(pd.Series([x["conversation"][-5:] for x in entries])))}) for s, e in errors.items()]
r = pd.DataFrame(rows)
heard = [[w for w in x.split() if not HESITATION.fullmatch(w)] for x in refs]
for s, out in output.items():
    ops = [o.tag for a, b in zip(refs, out) for o in Levenshtein.editops(a.split(), b.split())]
    assert len(ops) == errors[s].sum(), s
    for tag, column in (("replace", "substitutions"), ("delete", "deletions"), ("insert", "insertions")):
        r.loc[r.system == s, column] = 100 * ops.count(tag) / words.sum()
    r.loc[r.system == s, "without_hesitations"] = 100 * sum(Levenshtein.distance(a, [w for w in b.split() if not HESITATION.fullmatch(w)]) for a, b in zip(heard, out)) / sum(map(len, heard))
r["hesitations"] = words.sum() - sum(map(len, heard))
r["best_possible"] = r.system.map({"recogniser": 100 * lists["plain"].groupby("utt").errors.min().sum() / words.sum(), "word fusion": 100 * lists["words"].groupby("utt").errors.min().sum() / words.sum()})
r.to_csv(T / "new_corpus.csv", index=False)
pickle.dump(errors | {f"{s} without the rule": e for s, e in raw.items()}, open(HERE / "results/new_corpus_errors.pkl", "wb"))
print(pd.DataFrame(extra).round(3).to_string(index=False))
print(len(refs), "utterances", words.sum(), "words", k, "conversations\n", r[["system", "wer", "low", "high", "change", "substitutions", "deletions", "insertions", "without_hesitations", "best_possible"]].round(2).to_string(index=False), "\n", t.round(4).to_string(index=False))
