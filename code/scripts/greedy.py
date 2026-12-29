"""Greedy decoding of the recogniser: the most probable unit of every frame, then repeats and blanks removed. No search, no language model.
Usage: greedy.py        writes lists/greedy.parquet (set, utt, text, errors) from the stored log-probabilities"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import sentencepiece

from make_lists import MANIFESTS
from scoring import clean, word_errors

HERE = Path(__file__).resolve().parents[1]
BLANK = 128


def one_set(corpus):
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(HERE / "models/asr_tokenizer.model"))
    frames, offsets = np.load(HERE / f"logprobs/{corpus}.npy", mmap_mode="r"), np.load(HERE / f"logprobs/{corpus}.offsets.npy")
    best = np.concatenate([np.asarray(frames[i : i + 200_000]).argmax(1) for i in range(0, len(frames), 200_000)])
    refs = [clean(json.loads(line)["text"]) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    out = []
    for a, b in zip(offsets[:-1], offsets[1:]):
        x = best[a:b]
        x = x[np.r_[True, x[1:] != x[:-1]]] if len(x) else x
        out.append(clean(tokenizer.decode(x[x != BLANK].tolist())))
    errors = [word_errors(r, t) for r, t in zip(refs, out, strict=True)]
    print(f"{corpus:10s} WER {100 * sum(errors) / sum(len(r.split()) for r in refs):.3f}", flush=True)
    return pd.DataFrame(dict(set=corpus, utt=range(len(out)), text=out, errors=errors))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        pd.concat(pool.map(one_set, MANIFESTS), ignore_index=True).to_parquet(HERE / "lists/greedy.parquet", index=False)
