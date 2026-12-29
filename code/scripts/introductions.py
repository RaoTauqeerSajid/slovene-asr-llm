"""How often do the answers of the prompted LLMs begin with an introduction ("Pravilni transkript za te hipoteze je:"), and what does its removal (scoring.INTRODUCTION)
change? For hypothesis selection also: how often is the answer none of the hypotheses, so that the closest one has to be taken?

Usage: introductions.py        after evaluate.py; writes results/tables/introductions.csv (all prompts with ten hypotheses of the plain search)"""
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import scoring
from evaluate import TESTS, WORDS, first_errors, refs, ten_best

HERE = Path(__file__).resolve().parents[1]


def one(file):
    kind = re.sub(r"_n10_ARTUR-dev$", "", file.stem)
    selection = kind.split("+")[0] == "selection"
    row, wers = dict(model=file.parent.name, prompt=kind), {}
    for part, corpora in (("dev", ["ARTUR-dev"]), ("test", TESTS)):
        files = [file.parent / f"{kind}_n10_{c}.parquet" for c in corpora]
        if not all(f.exists() for f in files):
            continue
        n = dict.fromkeys(("answers", "introductions", "not_in_list", "empty"), 0)
        change = []
        for c, f in zip(corpora, files):
            answers = pd.read_parquet(f).sort_values("utt").answer.tolist()
            total = 0
            for r, a, h, first in zip(refs(c), answers, ten_best()[c], first_errors()[c][0], strict=True):
                bare = scoring.PROMPT_TAG.sub(" ", scoring.PROBABILITY.sub(" ", a))
                text = scoring.clean(scoring.INTRODUCTION.sub(" ", bare))
                n["answers"] += 1
                n["empty"] += not text
                n["not_in_list"] += bool(text) and text not in h
                if not scoring.INTRODUCTION.search(bare):
                    continue
                n["introductions"] += 1
                old = scoring.clean(bare)  # the answer with its introduction
                if selection:
                    pick = lambda t: min(h, key=lambda x: scoring.Levenshtein.distance(t, x)) if t else h[0]  # noqa: B023, E731
                    before, after = pick(old), pick(text)
                else:
                    before, after = scoring.unbroken(old, h), scoring.unbroken(text, h)
                total += scoring.word_errors(r, before) - scoring.word_errors(r, after)
            change.append(100 * total / WORDS[c].sum())
        row |= {f"{k}_{part}": v for k, v in n.items()} | {f"wer_lowered_{part}": float(np.mean(change))}
    return row


if __name__ == "__main__":
    for c in ("ARTUR-dev", *TESTS):
        refs(c)
    ten_best(), first_errors()
    with ProcessPoolExecutor(3) as pool:
        t = pd.DataFrame(pool.map(one, sorted((HERE / "results/prompting").glob("*/*_n10_ARTUR-dev.parquet"))))
    t = t[t.prompt != "h2t"]
    t.to_csv(HERE / "results/tables/introductions.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(t.round(3).to_string(index=False))
