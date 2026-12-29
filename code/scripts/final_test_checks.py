"""How much do the results of the final test (ROG-dialog, new_corpus.py) depend on single conversations and speakers? None of this was planned before the test.
Usage: final_test_checks.py        after new_corpus.py; writes results/tables/{final_one_out,final_extra}.csv and final_speakers.json"""
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from compare import ADAPTED, PARENTS

HERE = Path(__file__).resolve().parents[1]
ROOT, T, DRAWS = HERE / "work/round4/rogroot", HERE / "results/tables", 100_000
E = pickle.load(open(HERE / "results/new_corpus_errors.pkl", "rb"))
entries = [json.loads(line) for line in open(ROOT / "data/rog.nemo", encoding="utf-8")]
plain = pd.read_parquet(ROOT / "lists/plain_clean.parquet")
words = pd.read_csv(HERE / "release/final_test/utterances_and_word_errors.csv")
words = words[next(c for c in words if "word" in c and "refer" in c)].to_numpy()
assert len(words) == len(entries) == len(E["recogniser"]) and words.sum() == 42646
for k, label in (("plain", "best of the plain lists"), ("words", "best of the fusion lists")):
    E[label] = pd.read_parquet(ROOT / f"lists/{k}_clean.parquet").groupby("utt").errors.min().sort_index().to_numpy()
talk = pd.Series([e["conversation"] for e in entries])
names = list(pd.unique(talk))
g = pd.factorize(talk)[0]
PAIRS = [("SlovenianGPT", "recogniser"), ("mapping", "recogniser"), ("word fusion", "recogniser"), ("word fusion + SlovenianGPT", "recogniser"), ("SlovenianGPT", "word fusion"), ("word fusion + SlovenianGPT", "SlovenianGPT"),
         ("word fusion > mapping", "word fusion + SlovenianGPT"), ("mapping", "SlovenianGPT"), ("mapping", "SlovenianGPT, N=10"), ("mapping without the rule", "SlovenianGPT, N=10"), ("best of the fusion lists", "best of the plain lists"), ("speech", "recogniser"), ("GaMS-2B", "Gemma-2-27B"), *PARENTS.items(), ("word fusion", "subword fusion"),
         *(("word fusion", s) for s in ("OPT-1.3B", "Gemma-2-2B", "Mistral-7B", "Llama-3.1-8B", "EuroLLM-9B", "Gemma-2-9B", "Gemma-3-12B", "Gemma-2-27B", "Gemma-3-27B"))]

# speakers: in how many conversations, and which conversations are joined by a common speaker
who = pd.DataFrame(dict(talk=talk, speaker=[e["speaker"] for e in entries]))
per = who.groupby("speaker").talk.nunique()
joined = np.arange(len(names))
for _, x in who.groupby("speaker").talk.unique().items():
    k = [names.index(t) for t in x]
    joined[np.isin(joined, joined[k])] = joined[k].min()
groups = len(set(joined))
json.dump(dict(speakers=len(per), in_several=int((per > 1).sum()), most=int(per.max()), conversations=len(names), groups_without_common_speaker=groups), open(T / "final_speakers.json", "w"))
print(per[per > 1].to_dict(), "groups", groups)


def boot(group, seed=(0, 6)):
    k = group.max() + 1
    d = np.random.default_rng(list(seed)).multinomial(k, np.full(k, 1 / k), size=DRAWS)
    total = d @ np.bincount(group, words, k)
    return lambda s: 100 * (d @ np.bincount(group, E[s], k)) / total


W = np.bincount(g, words)
by = {s: np.bincount(g, e, len(names)) for s, e in E.items()}
by_talk, by_group = boot(g), boot(pd.factorize(joined[g])[0])
rows, extra = [], []
signs = np.array(list(itertools.product((-1, 1), repeat=len(names))))  # exact test as in new_corpus.py
for a, b in PAIRS:
    out = [100 * ((by[a].sum() - by[a][i]) - (by[b].sum() - by[b][i])) / (W.sum() - W[i]) for i in range(len(names))]
    single = 100 * (by[a] - by[b]) / W
    e = (by[a] - by[b]).astype(np.int64)
    d, h = by_talk(a) - by_talk(b), by_group(a) - by_group(b)
    rows.append(dict(system=a, against=b, difference=100 * (by[a].sum() - by[b].sum()) / W.sum(), low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), low_joined=np.percentile(h, 2.5), high_joined=np.percentile(h, 97.5), smallest=min(out), largest=max(out),
                     better=int((single < 0).sum()), worse=int((single > 0).sum()), equal_mean=single.mean(), p_exact=(np.abs(signs @ e) >= abs(e.sum())).mean(), **{n[-5:]: v for n, v in zip(names, out)}, **{f"only {n[-5:]}": v for n, v in zip(names, single)}))
t = pd.DataFrame(rows)
t.to_csv(T / "final_one_out.csv", index=False)
print(t.iloc[:, :13].round(3).to_string(index=False))
print("words per conversation", dict(zip([n[-5:] for n in names], W.tolist())))
print({s: round(100 * E[s].sum() / words.sum(), 3) for s in ("mapping", "SlovenianGPT", "best of the plain lists", "best of the fusion lists")})
