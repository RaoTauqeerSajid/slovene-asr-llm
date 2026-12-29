"""Score of every text under a word n-gram model of KenLM: log-probability (natural logarithm) with sentence start and end, minus a penalty for words
that are not in the vocabulary of the model.

The penalty is 10 ln 10 = 23.03 for every unknown word, i.e. a probability that is 10^10 times smaller, and grows with the number of letters if the word
has more than six. It follows the decoder pyctcdecode (default values, not tuned) and is needed above all in a search, where a hypothesis could otherwise
join many words into one unknown word and pay for it only once (word_beam.cpp).
Usage: ngram_score.py <model.binary> <texts.parquet> <out.npy>"""
import sys
from concurrent.futures import ProcessPoolExecutor

import kenlm
import numpy as np

UNKNOWN = 10 * np.log(10)


class Scorer:
    def __init__(self, file):
        self.model, self.cost = kenlm.Model(file), {}

    def penalty(self, text):
        total = 0.0
        for w in text.split():
            c = self.cost.get(w)
            if c is None:
                c = self.cost[w] = 0.0 if w in self.model else UNKNOWN * max(1.0, len(w) / 6)
            total += c
        return total

    def __call__(self, text):
        return self.model.score(text, bos=True, eos=True) * np.log(10) - self.penalty(text)


_scorer = None


def score(job):
    global _scorer
    file, texts = job
    _scorer = _scorer or Scorer(file)
    return [_scorer(t) for t in texts]


if __name__ == "__main__":
    import pandas as pd

    MODEL, TEXTS, OUT = sys.argv[1:4]
    texts = pd.read_parquet(TEXTS, columns=["text"]).text.tolist()
    with ProcessPoolExecutor(8) as pool:
        values = np.concatenate([np.array(v) for v in pool.map(score, [(MODEL, texts[i : i + 100_000]) for i in range(0, len(texts), 100_000)])])
    assert len(values) == len(texts) and np.isfinite(values).all()
    np.save(OUT, values)
    model = kenlm.Model(MODEL)
    words = [w for t in texts[:200_000] for w in t.split()]
    print(f"{OUT}: {len(values)} texts, order {model.order}, unknown words in the first 200,000 texts {100 * np.mean([w not in model for w in words]):.2f} %")
