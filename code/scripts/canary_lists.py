"""Second recogniser (Canary-1B-v2): clean the N-best lists like those of the first recogniser and collect the texts that still need an LLM score.

  canary_lists.py          lists/canary/<set>.parquet -> lists/canary_clean.parquet, work/canary_texts.parquet
Digits become Slovene words first, as for all public recognisers (numbers_sl.py). Hypotheses that differ only in capital letters, punctuation or
the way a number is written are merged, and their probabilities are added. text_id counts within work/canary_texts.parquet. Test sets that are
not decoded yet are left out; new texts are added at the end of the table, so scores that exist stay valid."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from make_lists import MANIFESTS
from numbers_sl import spell_numbers
from scoring import clean, word_errors

HERE = Path(__file__).resolve().parents[1]


def one_set(corpus):
    refs = [clean(json.loads(line)["text"]) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    raw = pd.read_parquet(HERE / f"lists/canary/{corpus}.parquet")
    raw["text"] = [clean(spell_numbers(t or "")) for t in raw.text]
    first = raw[raw["rank"] == 0].sort_values("utt").text.tolist()
    top = raw.groupby(["utt", "text"], sort=False).score.transform("max")
    raw["p"] = np.exp(raw.score - top)
    m = raw.groupby(["utt", "text"], sort=False).agg(top=("score", "max"), p=("p", "sum")).reset_index()
    m["score"] = m.top + np.log(m.p)
    m = m.sort_values(["utt", "score"], ascending=[True, False], kind="stable")
    m["rank"] = m.groupby("utt").cumcount()
    m["errors"] = [word_errors(refs[u], t) for u, t in zip(m.utt, m.text)]
    m["chars"] = m.text.str.len()
    m.insert(0, "set", corpus)
    words = sum(len(r.split()) for r in refs)
    best = m[m["rank"] == 0]
    assert len(best) == len(refs) == len(first)
    print(f"{corpus:10s} {len(raw)} -> {len(m)} distinct ({len(m) / len(refs):.1f} per utterance), first raw {100 * sum(map(word_errors, refs, first)) / words:.2f}, "
          f"first merged {100 * best.errors.sum() / words:.2f}, best possible {100 * m.groupby('utt').errors.min().sum() / words:.2f}", flush=True)
    return m[["set", "utt", "rank", "score", "text", "chars", "errors"]]


if __name__ == "__main__":
    ready = [c for c in MANIFESTS if (HERE / f"lists/canary/{c}.parquet").exists()]
    with ProcessPoolExecutor(4) as pool:
        f = pd.concat(pool.map(one_set, ready), ignore_index=True)
    table = HERE / "work/canary_texts.parquet"
    known = pd.read_parquet(table).text.tolist() if table.exists() else []
    index = {t: i for i, t in enumerate(known)}
    for t in f.text.unique():
        index.setdefault(t, len(index))
    f["text_id"] = f.text.map(index).astype("int64")
    f.drop(columns="text").to_parquet(HERE / "lists/canary_clean.parquet", index=False)
    pd.DataFrame({"text": list(index)}).to_parquet(table, index=False)
    print(len(f), "hypotheses,", len(index), "distinct texts,", len(known), "of them known before; sets", ready)
