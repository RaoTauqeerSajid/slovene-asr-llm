"""WER of the search with a word 4-gram model (word_fusion.py): first hypothesis after cleaning and merging, and best possible choice from the list.
Usage: fusion_wer.py <name of the lists> ...        writes results/fusion/<name>_wer.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from evaluate import TESTS, WORDS
from make_lists import MANIFESTS, one_set

HERE = Path(__file__).resolve().parents[1]


def one(job):
    name, corpus = job
    f = one_set(name, corpus)
    words = WORDS[corpus].sum()
    return name, corpus, 100 * f[f["rank"] == 0].errors.sum() / words, 100 * f.groupby("utt").errors.min().sum() / words


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for name, corpus, wer, oracle in pool.map(one, [(n, c) for n in sys.argv[1:] for c in MANIFESTS]):
            out.setdefault(name, {})[corpus] = wer
            out[name].setdefault("oracles", {})[corpus] = oracle
    for name, r in out.items():
        r["mean"], r["oracle"] = float(np.mean([r[c] for c in TESTS])), float(np.mean([r["oracles"][c] for c in TESTS]))
        json.dump(r, open(HERE / f"results/fusion/{name}_wer.json", "w"), indent=1)
        print(name, {k: round(v, 3) for k, v in r.items() if k != "oracles"})
