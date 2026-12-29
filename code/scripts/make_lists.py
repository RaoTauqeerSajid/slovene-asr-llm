"""Clean hypothesis lists: remove event symbols, merge hypotheses that become identical, keep the N best.

Two raw hypotheses that differ only in event marks are the same transcript, so their probabilities are added (log-sum-exp).
Output per list family (plain, 4gram): lists/<name>_clean.parquet with columns set, utt, rank, score, text_id, words, chars, errors
and one shared table of unique texts, work/texts.parquet, for the LLMs to score. For the search with a word 4-gram model (word_fusion.py) there is
also a column first_pass, the score without the share of that model and without the length term.

Usage: make_lists.py <name>[,<name>...]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from scoring import CORPORA, clean, word_errors

HERE = Path(__file__).resolve().parents[1]
HOME = HERE.parent
DATA = HOME.parent / "datasets"
MANIFESTS = {"ARTUR-dev": HOME / "manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo"}
MANIFESTS |= {name: DATA / f"{path}.nemo" for name, path in CORPORA}


def one_set(name, corpus):
    refs = [clean(json.loads(line)["text"]) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    fusion = HERE / f"results/fusion/{name}.json"
    if fusion.exists():
        w = json.load(open(fusion))
        raw = pd.read_csv(HERE / f"lists/{name}/{corpus}_width100.tsv", sep="\t", header=None, names=["utt", "score", "lm", "length", "text"], quoting=3, keep_default_na=False)
    else:
        raw = pd.read_parquet(HERE / f"lists/{name}/{corpus}_width100.parquet")
    raw["text"] = raw.text.map(clean)
    top = raw.groupby(["utt", "text"], sort=False).score.transform("max")
    raw["p"] = np.exp(raw.score - top)
    merged = raw.groupby(["utt", "text"], sort=False).agg(top=("score", "max"), p=("p", "sum")).reset_index()
    merged["score"] = merged.top + np.log(merged.p)
    merged = merged.sort_values(["utt", "score"], ascending=[True, False], kind="stable")
    merged["rank"] = merged.groupby("utt").cumcount()
    merged["errors"] = [word_errors(refs[u], t) for u, t in zip(merged.utt, merged.text)]
    merged["chars"] = merged.text.str.len()
    if fusion.exists():  # equal texts have the same model score and length
        added = raw.groupby(["utt", "text"], sort=False)[["lm", "length"]].first().loc[list(zip(merged.utt, merged.text))]
        assert (added.length.to_numpy() == merged.chars.to_numpy()).all()
        merged["first_pass"] = merged.score.to_numpy() - w["alpha"] * added.lm.to_numpy() - w["beta"] * added.length.to_numpy()
    merged.insert(0, "set", corpus)
    words = sum(len(r.split()) for r in refs)
    best = merged[merged["rank"] == 0]
    assert len(best) == len(refs)
    oracle = merged.groupby("utt").errors.min().sum()
    print(f"{name:6s} {corpus:10s} {len(raw)} -> {len(merged)} distinct ({len(merged) / len(refs):.1f} per utterance), "
          f"1-best WER {100 * best.errors.sum() / words:.3f}, best possible {100 * oracle / words:.3f}", flush=True)
    return merged[["set", "utt", "rank", "score", "text", "chars", "errors", *(["first_pass"] if fusion.exists() else [])]]


if __name__ == "__main__":
    table = HERE / "work/texts.parquet"
    known = pd.read_parquet(table).text.tolist() if table.exists() else []
    index = {t: i for i, t in enumerate(known)}
    frames = {}
    for name in sys.argv[1].split(","):
        with ProcessPoolExecutor(len(MANIFESTS)) as pool:
            frame = pd.concat(pool.map(one_set, [name] * len(MANIFESTS), MANIFESTS), ignore_index=True)
        for t in frame.text.unique():
            if t not in index:
                index[t] = len(index)
        frame["text_id"] = frame.text.map(index).astype("int64")
        frames[name] = frame.drop(columns="text")
    part = table.with_suffix(".part")
    pd.DataFrame({"text": list(index)}).to_parquet(part, index=False)
    part.replace(table)  # in one step, because other jobs may read the table; old texts keep their numbers
    for name, frame in frames.items():  # after the texts that they point to
        frame.to_parquet(HERE / f"lists/{name}.part", index=False)
        (HERE / f"lists/{name}.part").replace(HERE / f"lists/{name}_clean.parquet")
    print(f"{len(index)} unique texts in {table} ({len(known)} were there before)")
