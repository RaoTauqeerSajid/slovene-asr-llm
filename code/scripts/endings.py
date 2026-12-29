"""Substitutions in which only the end of the word differs (error_analysis.ending), for the recogniser, the six pairs of an adapted LLM and its parent, and
the word 4-gram model. endings_pairs.csv: errors per 100 reference words (mean of the six test sets), counts over all of them, and the relative change against
the recogniser with 95 % intervals, for endings and for all other substitutions, and the difference between an adapted LLM and its parent.
endings_examples.csv: utterances whose errors rescoring with SlovenianGPT removes or adds, for the table of examples.
Usage: endings.py        after tune.py"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from compare import PARENTS
from error_analysis import kinds
from evaluate import TESTS, WORDS, interval, refs, sums
from tune import load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results/tables"
SYSTEMS = ["recogniser", "word fusion", "Words-all", *(s for p in PARENTS.items() for s in p)]


def texts_of(system):
    """{test set: text ids of the chosen hypotheses}"""
    out = {}
    for c in TESTS:
        f = pd.read_parquet(HERE / f"lists/{'words' if system == 'word fusion' else 'plain'}_clean.parquet", filters=[("set", "==", c), ("rank", "<", 1 if system in ("recogniser", "word fusion") else 100)])
        if system in ("recogniser", "word fusion"):
            out[c] = f.sort_values("utt").text_id.to_numpy()
            continue
        r = pickle.load(open(HERE / f"results/rescoring/plain__{system}.pkl", "rb"))[100]
        first, second, chars, errors = matrices(f, load_scores("plain", system, c, mmap_mode="r"), 100)
        pick = (first + r["alpha"] * second + r["beta"] * chars).argmax(1)
        ids = np.zeros(first.shape, dtype=np.int64)
        ids[f.utt.to_numpy(), f["rank"].to_numpy()] = f.text_id
        out[c] = ids[np.arange(len(pick)), pick]
        assert (errors[np.arange(len(pick)), pick] == r["errors"][c]).all()
    return out


def count(job):
    system, ids = job
    table = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"]
    texts = {c: table.take(i).to_pylist() for c, i in ids.items()}
    k = {c: [kinds(a, b) for a, b in zip(refs(c), texts[c], strict=True)] for c in TESTS}
    return system, {c: np.array([[x["ending"], x["other_substitution"]] for x in v]) for c, v in k.items()}, texts if system in ("recogniser", "SlovenianGPT") else None


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        ids = dict(zip(SYSTEMS, pool.map(texts_of, SYSTEMS)))
        found = {s: (k, t) for s, k, t in pool.map(count, ids.items())}
    draws = 0
    for c in TESTS:
        x = sums(c, [found[s][0][c][:, j] for s in SYSTEMS for j in (0, 1)] + [WORDS[c]])
        draws = draws + (100 * x[:, :-1] / x[:, -1:]).reshape(len(x), len(SYSTEMS), 2) / len(TESTS)
    rate = np.array([[np.mean([100 * found[s][0][c][:, j].sum() / WORDS[c].sum() for c in TESTS]) for j in (0, 1)] for s in SYSTEMS])
    rows = []
    for i, s in enumerate(SYSTEMS):
        row = dict(system=s, parent=PARENTS.get(s, ""), endings=sum(int(found[s][0][c][:, 0].sum()) for c in TESTS), others=sum(int(found[s][0][c][:, 1].sum()) for c in TESTS), rate_endings=rate[i, 0], rate_others=rate[i, 1])
        for j, name in enumerate(("endings", "others")):
            d = 100 * (draws[:, i, j] / draws[:, 0, j] - 1)
            row |= {f"change_{name}": 100 * (rate[i, j] / rate[0, j] - 1), f"low_{name}": interval(d)[0], f"high_{name}": interval(d)[1]}
        if s in PARENTS:  # is the additional gain of the adapted LLM larger for endings than for other substitutions?
            p = SYSTEMS.index(PARENTS[s])
            value = lambda r: 100 * ((r[..., i, 0] - r[..., p, 0]) / r[..., 0, 0] - (r[..., i, 1] - r[..., p, 1]) / r[..., 0, 1])  # noqa: E731
            row |= dict(extra_for_endings=float(value(rate)), extra_low=interval(value(draws))[0], extra_high=interval(value(draws))[1])
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "endings_pairs.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.round(2).to_string(index=False))
    from scoring import word_errors

    examples = []
    a, b = found["recogniser"][1], found["SlovenianGPT"][1]
    for c in TESTS:
        for u, (r, x, y) in enumerate(zip(refs(c), a[c], b[c])):
            if x != y and 5 <= len(r.split()) <= 14:
                examples.append(dict(corpus=c, utterance=u, reference=r, recogniser=x, rescored=y, before=word_errors(r, x), after=word_errors(r, y)))
    pd.DataFrame(examples).to_csv(OUT / "endings_examples.csv", index=False)
    print(len(examples), "utterances of 5 to 14 words changed by SlovenianGPT")
