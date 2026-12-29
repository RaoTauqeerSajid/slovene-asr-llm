"""Further views on the main methods: character error rate, WER over all words together, and WER of known and new speakers in ARTUR (in the task
in which all new speakers were recorded, commands for a smart home).

cer_pairs.csv: differences of the mean CER with 95 % intervals. error_kinds.csv: substitutions, deletions and insertions of every method. without_one_set.csv:
mean WER of the main systems if one test set is left out.
For rescoring, the chosen hypothesis is looked up again, so that its text can be compared with the reference character by character.
Usage: other_measures.py        after evaluate.py; writes results/tables/other_measures.csv"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

from evaluate import TESTS, WORDS, greedy_texts, guard, interval, refs, sums, ten_best
from make_lists import DATA, MANIFESTS
from scoring import artur_speaker, clean_prompted, map_selection
from tune import load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
chosen = {c["method"]: c for c in pickle.load(open(HERE / "results/tables/chosen.pkl", "rb"))}
texts = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"]


def rescored(name, scorer, n=100):
    """Text of the chosen hypothesis of every utterance."""
    r = pickle.load(open(HERE / f"results/rescoring/{name}__{scorer}.pkl", "rb"))[n] if scorer else None
    llm = np.load(HERE / f"scores/{scorer}.npy", mmap_mode="r") if scorer else None
    out = {}
    for c in TESTS:
        f = pd.read_parquet(HERE / f"lists/{name}_clean.parquet", filters=[("set", "==", c), ("rank", "<", n if scorer else 1)]).sort_values(["utt", "rank"])
        if scorer:
            f = f.assign(total=f.score + r["alpha"] * llm[f.text_id.to_numpy()] + r["beta"] * f.chars)
            f = f.loc[f.groupby("utt").total.idxmax()].sort_values("utt")
            assert (f.errors.to_numpy() == r["errors"][c]).all(), (name, scorer, c)
        out[c] = texts.take(f.text_id.to_numpy()).to_pylist()
    return out


def answers(label, lists="plain"):
    """Outputs of a prompted or fine-tuned LLM. The label is "<model>, N=<n>" (selection, or mapping for the fine-tuned models) or
    "<model>, <prompt>[+en][+scores], N=<n>", as evaluate.py writes it."""
    folder, *kind, n = label.split(", ")
    kind, n = kind[0] if kind else "h2t" if "h2t" in folder else "selection", int(n[2:])
    out = {}
    for c in TESTS:
        a = pd.read_parquet(HERE / f"results/prompting{'' if lists == 'plain' else '_' + lists}/{folder}/{kind}_n{n}_{c}.parquet").sort_values("utt").answer.tolist()
        out[c] = [map_selection(x, h[:n]) for x, h in zip(a, ten_best(lists)[c])] if kind.split("+")[0] == "selection" else guard(c, [clean_prompted(x) for x in a], lists)[0]
    return out


def scorer_of(method):
    return chosen[method]["label"].split(", N=")[0], int(chosen[method]["label"].split("N=")[1])


outputs = {"ASR greedy": greedy_texts(), "ASR alone": rescored("plain", None), "ASR + 4-gram": rescored("4gram", None)}
for m in ("N-gram rescoring", "Masked rescoring", "Causal rescoring"):
    if m in chosen:
        outputs[m] = rescored("plain", *scorer_of(m))
outputs["ASR + 4-gram + causal rescoring"] = rescored("4gram", *scorer_of("ASR + 4-gram + causal rescoring"))
if "ASR + word 4-gram" in chosen:
    outputs["ASR + word 4-gram"] = rescored("words", None)
for method, lists in (("N-gram and causal rescoring", "plain"), ("ASR + word 4-gram + causal rescoring", "words")):
    if method not in chosen:
        continue
    pair = chosen[method]["label"].split(", N=")[0]
    r = pickle.load(open(HERE / f"results/rescoring_combined/{'' if lists == 'plain' else lists + '__'}{pair}.pkl", "rb"))
    a, b = (load_scores(lists, x, mmap_mode="r") for x in pair.split("+"))
    out = {}
    for c in TESTS:
        f = pd.read_parquet(HERE / f"lists/{lists}_clean.parquet", filters=[("set", "==", c), ("rank", "<", 100)]).sort_values(["utt", "rank"], ignore_index=True)
        i, first = f.text_id.to_numpy(), f.score if lists == "plain" else f.first_pass
        total = (first.astype("float32") + np.float32(r["alpha"]) * a[i].astype("float32") + np.float32(r["gamma"]) * b[i].astype("float32") + np.float32(r["beta"]) * f.chars.astype("float32")).astype("float64")
        out[c] = texts.take(f.loc[total.groupby(f.utt).idxmax()].sort_values("utt").text_id.to_numpy()).to_pylist()
    outputs[method] = out
for m in ("GEC prompting", "Hypothesis selection", "H2T mapping"):
    if m in chosen:
        outputs[m] = answers(chosen[m]["label"])
for m in ("mapping", "correction", "selection"):
    if f"ASR + word 4-gram + {m}" in chosen:
        outputs[f"ASR + word 4-gram + {m}"] = answers(chosen[f"ASR + word 4-gram + {m}"]["label"], "words")
folder = HERE / "results/salm_test" / chosen["SALM"]["label"]
if (folder / "VoxPopuli.parquet").exists():
    outputs["SALM"] = {c: guard(c, [clean_prompted(t) for t in pd.read_parquet(folder / f"{c}.parquet").sort_values("utt").text])[0] for c in TESTS}
speakers = {artur_speaker(json.loads(line)) for line in open(DATA / "artur/v1.0/nemo/train.nemo", encoding="utf-8")}
test = [json.loads(line) for line in open(MANIFESTS["ARTUR"], encoding="utf-8")]
known = np.array([artur_speaker(e) in speakers for e in test])
home = np.array(["/Artur-N-PDom-RT/" in e["audio_filepath"] for e in test])  # "pametni dom", smart home
assert home[~known].all()
slovenian = pickle.load(open(HERE / "results/rescoring/plain__SlovenianGPT.pkl", "rb"))[100]["errors"]["ARTUR"]  # quoted in the text, also if another model is the best one
json.dump({k: 100 * float(slovenian[m].sum() / WORDS["ARTUR"][m].sum()) for k, m in (("new", ~known), ("known", known & home))}, open(HERE / "results/tables/new_speakers.json", "w"))
rows, wrong = [], {}
for m, out in outputs.items():
    e = chosen[m]["errors"]
    wrong[m] = {c: np.array([Levenshtein.distance(a, b) for a, b in zip(refs(c), out[c], strict=True)]) for c in TESTS}  # characters, spaces included
    cer = {c: 100 * wrong[m][c].sum() / sum(len(a) for a in refs(c)) for c in TESTS}
    split = lambda k: 100 * e["ARTUR"][k].sum() / WORDS["ARTUR"][k].sum()  # noqa: E731
    rows.append(dict(method=m, configuration=chosen[m]["label"], mean_wer=np.mean([100 * e[c].sum() / WORDS[c].sum() for c in TESTS]), pooled_wer=100 * sum(e[c].sum() for c in TESTS) / sum(WORDS[c].sum() for c in TESTS),
                     mean_cer=np.mean(list(cer.values())), **{f"cer {c}": v for c, v in cer.items()}, new_speakers=split(~known), known_speakers_same_task=split(known & home)))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/other_measures.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30)
print(t.drop(columns="configuration").round(2).to_string(index=False))
print("ARTUR test: utterances of new speakers", int((~known).sum()), "| of known speakers in the same task", int((known & home).sum()))

names, draws = list(wrong), 0
for c in TESTS:
    x = sums(c, [wrong[m][c] for m in names] + [np.array([len(a) for a in refs(c)])])
    draws = draws + 100 * x[:, :-1] / x[:, -1:] / len(TESTS)
cer = t.set_index("method").mean_cer
word_fusion, fused = "ASR + word 4-gram", "ASR + word 4-gram + causal rescoring"
pairs = [(m, "ASR alone") for m in names if m != "ASR alone"] + [(fused, "Causal rescoring"), (fused, word_fusion), (word_fusion, "N-gram rescoring"), (word_fusion, "Causal rescoring"), ("H2T mapping", "Causal rescoring"), ("N-gram and causal rescoring", "Causal rescoring"),
                                                                  ("ASR + 4-gram + causal rescoring", "Causal rescoring"), ("H2T mapping", word_fusion), (f"{word_fusion} + mapping", fused)]
q = pd.DataFrame([dict(system=a, against=b, difference=cer[a] - cer[b], **dict(zip(("low", "high"), interval(draws[:, names.index(a)] - draws[:, names.index(b)])))) for a, b in pairs])
q.to_csv(HERE / "results/tables/cer_pairs.csv", index=False)
print(q.round(3).to_string(index=False))


def kinds(corpus, texts):
    count = np.zeros(3)
    for a, b in zip(refs(corpus), texts, strict=True):
        for op in Levenshtein.editops(a.split(), b.split()):
            count[("replace", "delete", "insert").index(op.tag)] += 1
    return 100 * count / WORDS[corpus].sum()


k = pd.DataFrame([dict(method=m, **dict(zip(("substitutions", "deletions", "insertions"), np.mean([kinds(c, out[c]) for c in TESTS], 0)))) for m, out in outputs.items()])
k["wer"] = k[["substitutions", "deletions", "insertions"]].sum(axis=1)
assert np.allclose(k.wer, t.mean_wer), "the kinds of errors do not add up to the WER"
k.to_csv(HERE / "results/tables/error_kinds.csv", index=False)
print(k.round(2).to_string(index=False))
one = pd.DataFrame([dict(method=m, **{f"without {c}": np.mean([100 * chosen[m]["errors"][d].sum() / WORDS[d].sum() for d in TESTS if d != c]) for c in TESTS}) for m in outputs])
one.to_csv(HERE / "results/tables/without_one_set.csv", index=False)
print(one.round(2).to_string(index=False))
