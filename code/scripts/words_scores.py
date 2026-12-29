"""Scores of the word 4-gram model for the lists of the search with this model, taken from the output of the search (word_beam.cpp).
Usage: words_scores.py [<name of the lists>]        after make_lists.py words; writes scores/words/Words-all.npy (row = text_id) and compares it with scores/Words-all.npy for
texts that both have (with scores/raw/Words-all.npy for lists without the penalty for unknown words)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from make_lists import MANIFESTS
from scoring import clean

HERE = Path(__file__).resolve().parents[1]
LISTS = sys.argv[1] if len(sys.argv) > 1 else "words"
texts = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"]
lists = pd.read_parquet(HERE / f"lists/{LISTS}_clean.parquet", columns=["set", "utt", "text_id"])
out = np.full(len(texts), np.nan)
for c in MANIFESTS:
    raw = pd.read_csv(HERE / f"lists/{LISTS}/{c}_width100.tsv", sep="\t", header=None, names=["utt", "score", "lm", "length", "text"], usecols=["utt", "lm", "text"], quoting=3, keep_default_na=False)
    raw["text"] = raw.text.map(clean)
    value = raw.drop_duplicates(["utt", "text"]).set_index(["utt", "text"]).lm
    part = lists[lists["set"] == c]
    out[part.text_id.to_numpy()] = value.loc[list(zip(part.utt, texts.take(part.text_id.to_numpy()).to_pylist()))].to_numpy()
used = np.unique(lists.text_id.to_numpy())
assert np.isfinite(out[used]).all()
plain = np.load(HERE / ("scores/raw/Words-all.npy" if "no_penalty" in LISTS else "scores/Words-all.npy"))
both = used[used < len(plain)]
d = np.abs(out[both] - plain[both])
print(f"{len(used)} texts; {len(both)} of them also have a score from ngram_score.py, largest difference {d.max():.5f}, more than 0.001 in {int((d > 1e-3).sum())}")
(HERE / f"scores/{LISTS}").mkdir(exist_ok=True)
np.save(HERE / f"scores/{LISTS}/Words-all.npy", out)
