"""Were the ARTUR development and test utterances in the training data of the recogniser? The splits of ARTUR were made by utterance, so many recordings
(for read speech: speakers) have parts in the training split and in the other two. Within the same recording, voice, microphone and topic are the same, so
if the test parts had been trained on, the recogniser would make as few errors in them as in the training parts.
First hypotheses: training split from the lists for the mapping models (utterances without event tags, 1 to 17 s), the others from lists/plain_clean.parquet.
Usage: training_membership.py        writes results/tables/training_membership.csv"""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from make_lists import DATA, MANIFESTS
from scoring import clean, word_errors

HERE = Path(__file__).resolve().parents[1]
HUB = HERE.parent / ".cache/huggingface/hub/datasets--aklemen--ctc-h2t/snapshots"


def recording(path):
    kind = re.search(r"/Artur-([BJNP])/", path)[1]
    return kind, re.search(r"Artur-B-G\d+", path)[0] if kind == "B" else path.rsplit("/", 1)[0]


def count(pairs):
    return [(word_errors(clean(r), clean(h)), len(clean(r).split())) for r, h in pairs]


if __name__ == "__main__":
    train = [json.loads(line) for line in open(DATA / "artur/v1.0/nemo/clean/train.nemo", encoding="utf-8")]
    d = pq.read_table(next(HUB.glob("*/data/*.parquet")))
    prompt = pd.Series([p[0]["content"] for p in d["prompt"].to_pylist()])
    best = prompt.str.extract(r"(?s)hipoteza:\n(.*?)\n###")[0]
    assert best.notna().all() and [c[0]["content"] for c in d["completion"].to_pylist()[:5000]] == [e["text"] for e in train[:5000]], prompt[0]
    frames = [pd.DataFrame(dict(split="training", key=[recording(e["audio_filepath"]) for e in train], text=[e["text"] for e in train], best=best))]
    texts = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"]
    for split, name in (("development", "ARTUR-dev"), ("test", "ARTUR")):
        e = [json.loads(line) for line in open(MANIFESTS[name], encoding="utf-8")]
        f = pd.read_parquet(HERE / "lists/plain_clean.parquet", columns=["utt", "text_id"], filters=[("set", "==", name), ("rank", "==", 0)]).sort_values("utt")
        t = pd.DataFrame(dict(split=split, key=[recording(x["audio_filepath"]) for x in e], text=[x["text"] for x in e], best=texts.take(f.text_id.to_numpy()).to_pylist()))
        frames.append(t[[("<" not in x["text"]) and 1 <= x["duration"] <= 17 for x in e]])
    shared = set(frames[1].key) | set(frames[2].key)
    frames[0] = frames[0][frames[0].key.isin(shared)]
    t = pd.concat(frames, ignore_index=True)
    jobs = [list(zip(t.text[i : i + 20000], t.best[i : i + 20000])) for i in range(0, len(t), 20000)]
    with ProcessPoolExecutor(4) as pool:
        t[["errors", "words"]] = [x for part in pool.map(count, jobs) for x in part]
    t["kind"] = t.key.str[0]
    g = t.groupby(["split", "key"])[["errors", "words"]].sum()
    rows = []
    for split in ("development", "test"):
        for kind, label in (("BJNP", "all"), ("B", "read"), ("J", "public"), ("N", "non-public"), ("P", "parliament")):
            keys = [k for k in g.loc[split].index.intersection(g.loc["training"].index) if k[0] in kind]
            a, b = g.loc[split].loc[keys], g.loc["training"].loc[keys]
            weight = a.words / a.words.sum()  # training parts weighted like the words of the other split
            own = t[(t.split == split) & t.key.isin(keys)]
            tr = t[(t.split == "training") & t.key.isin(keys)]
            rows.append(dict(split=split, speech=label, recordings=len(keys), utterances=len(own), words=int(a.words.sum()), wer=100 * a.errors.sum() / a.words.sum(), wer_training_parts=100 * float((weight * b.errors / b.words).sum()),
                             correct=100 * float((weight * (own.errors == 0).groupby(own.key).mean().loc[keys]).sum()), correct_training_parts=100 * float((weight * (tr.errors == 0).groupby(tr.key).mean().loc[keys]).sum()), worse=100 * float((a.errors / a.words > b.errors / b.words).mean()), training_utterances=len(tr)))
    r = pd.DataFrame(rows)
    r.to_csv(HERE / "results/tables/training_membership.csv", index=False)
    print(r.round(2).to_string(index=False))
