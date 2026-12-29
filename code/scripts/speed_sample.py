"""Fixed random sample for the speed measurement: 200 utterances per test set, the first 100 of them also one by one.
Writes work/speed_sample.json with audio path, duration and, for the plain search and the searches with the subword and the word 4-gram model, the
cleaned N-best list (N = 100) with its text ids and first-pass scores."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from evaluate import TESTS
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
rng, sample = np.random.default_rng(0), []
FAMILIES = [("plain", ""), ("4gram", "_4gram"), *([("words", "_words")] if (HERE / "lists/words_clean.parquet").exists() else [])]
frames = {k: pd.read_parquet(HERE / f"lists/{k}_clean.parquet", filters=[("set", "in", TESTS), ("rank", "<", 100)]) for k, _ in FAMILIES}
for corpus in TESTS:
    entries = [json.loads(line) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    pick = rng.choice(len(entries), 200, replace=False)
    lists = {}
    for k, frame in frames.items():
        part = frame[(frame["set"] == corpus) & frame.utt.isin(pick)].sort_values(["utt", "rank"])
        lists[k] = {u: g for u, g in part.groupby("utt")}
    for n, u in enumerate(pick.tolist()):
        s = dict(set=corpus, utt=u, single=n < 100, audio=entries[u]["audio_filepath"], duration=float(entries[u]["duration"]))
        for k, tail in FAMILIES:
            s["text_ids" + tail], s["first_pass" + tail] = lists[k][u].text_id.tolist(), (lists[k][u].first_pass if k == "words" else lists[k][u].score).tolist()
        sample.append(s)
for _, tail in FAMILIES:
    ids = np.concatenate([s["text_ids" + tail] for s in sample])
    texts = iter(pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"].take(ids).to_pylist())
    for s in sample:
        s["texts" + tail] = [next(texts) for _ in s["text_ids" + tail]]
    print(len(ids), "hypotheses", tail or "plain")
if (HERE / "scores/words/Words-all.npy").exists():
    ngram = np.load(HERE / "scores/words/Words-all.npy", mmap_mode="r")
    for s in sample:
        s["ngram_words"] = ngram[s["text_ids_words"]].tolist()
old = json.load(open(HERE / "work/speed_sample.json")) if (HERE / "work/speed_sample.json").exists() else sample
assert [(s["set"], s["utt"], s["text_ids"]) for s in old] == [(s["set"], s["utt"], s["text_ids"]) for s in sample], "the sample has changed"
json.dump(sample, open(HERE / "work/speed_sample.part", "w"), ensure_ascii=False)
(HERE / "work/speed_sample.part").replace(HERE / "work/speed_sample.json")  # in one step, because a running measurement may read it
print(len(sample), "utterances,", round(sum(s["duration"] for s in sample) / 3600, 2), "h")
