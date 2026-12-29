"""Adds the penalty for unknown words (ngram_score.py) to the stored scores of the word 4-gram models that were calculated before the rule was introduced.
Usage: unknown_words.py        scores/raw/[canary/]Words-*.npy -> scores/[canary/]Words-*.npy"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ngram_score import Scorer

HERE = Path(__file__).resolve().parents[1]
JOBS = [("all", "texts", ""), ("10pct", "texts", ""), ("1pct", "texts", ""), ("artur", "texts", ""), ("all", "canary_texts", "canary/")]


def run(job):
    name, table, folder = job
    s = Scorer(str(HERE / f"models/words_{name}.binary"))  # without the n-grams that no hypothesis needs, but with the same vocabulary for these texts
    texts = pq.read_table(HERE / f"work/{table}.parquet", columns=["text"])["text"].to_pylist()
    raw = np.load(HERE / f"scores/raw/{folder}Words-{name}.npy")
    assert len(raw) <= len(texts)
    new = raw - np.array([s.penalty(t) for t in texts[: len(raw)]])
    test = np.random.default_rng(0).choice(len(raw), 3000, replace=False)
    largest = max(abs(s(texts[i]) - new[i]) for i in test)
    np.save(HERE / f"scores/{folder}Words-{name}.npy", new)
    return f"{folder}Words-{name}: {len(new)} texts, {100 * np.mean(new < raw):.1f} % with an unknown word; largest difference to ngram_score.py in 3,000 texts {largest:.6f}"


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(run, JOBS):
            print(line, flush=True)
