"""Word errors per utterance of the search with a smaller word 4-gram model, for comparisons with other systems (compare.py).
Usage: fusion_errors.py <name of the lists> ...        writes results/fusion/<name>_errors.pkl"""
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import TESTS
from make_lists import one_set

HERE = Path(__file__).resolve().parents[1]


def first(job):
    name, corpus = job
    f = one_set(name, corpus)
    return name, corpus, f[f["rank"] == 0].sort_values("utt").errors.to_numpy()


if __name__ == "__main__":
    out = {}
    with ProcessPoolExecutor(3) as pool:
        for name, corpus, errors in pool.map(first, [(n, c) for n in sys.argv[1:] for c in TESTS]):
            out.setdefault(name, {})[corpus] = errors
            if len(out[name]) == len(TESTS):
                pickle.dump(out[name], open(HERE / f"results/fusion/{name}_errors.pkl", "wb"))
