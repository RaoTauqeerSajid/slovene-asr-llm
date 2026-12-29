"""Do the results hold for sentences that were not found in the searched texts, and how large could the effect of memory be?

unseen.csv: mean WER of the main systems on groups of utterances (all; five or more words; not found; the same without FLEURS, which is public text) and
the paired differences of the leading systems with 95 % intervals.
memory.csv: what the extra gain of an LLM on verbatim sentences would be worth in points of the mean WER if memory were its only reason, under several
assumptions about the gain that a system without memory would have there:
  control      the same extra gain as the word 4-gram model (difference of the relative reductions); the value in the paper
  clipped      the same, but a negative value of a test set counts as zero
  parent       the same extra gain as the general model from which the LLM was made
  none         no extra gain at all
  ratio        the same ratio of the two gains as the word 4-gram model
  partial      clipped, plus the sentences of which only a part was found, treated in the same way
  Conversion: relative reduction x errors of the recogniser on the verbatim sentences / all words of the test set, summed over the test sets, divided by six.
points.csv: for the verbatim sentences and those that were not found, WER of the recogniser, of the best hypothesis in the list and after rescoring with SlovenianGPT, and
the gain in percentage points with the difference between the two groups.
matched.csv: the extra gain within one kind of speech and one range of length, where both groups have at least 800 words.
Usage: unseen.py        writes results/tables/{unseen,unseen_pairs,memory,points,matched}.csv (cluster bootstrap, 100,000 draws)"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import compare
from evaluate import TESTS, WORDS, bootstrap, interval, sums
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results/tables"
G = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
CONTROL = "Words-all"

if __name__ == "__main__":
    S = compare.load()
    base = S["recogniser"]
    names = [n for n in ("recogniser", "subword fusion", "word fusion", CONTROL, "correction", "selection", "mapping", "speech", *compare.ADAPTED, *compare.GENERAL, *(f"word fusion + {s}" for s in (*compare.ADAPTED, *compare.GENERAL))) if n in S]
    groups = {"all": {c: np.ones(len(WORDS[c]), bool) for c in TESTS}, "five or more words": {c: WORDS[c] >= 5 for c in TESTS}, "not found": {c: G[c] == "clean" for c in TESTS}}
    rows, pairs = [], []
    lead = [("SlovenianGPT", "word fusion"), ("GaMS-1B", "word fusion"), ("GaMS-9B", "word fusion"), ("GaMS-27B", "word fusion"), ("word fusion + SlovenianGPT", "SlovenianGPT"), ("word fusion + SlovenianGPT", "word fusion"), ("word fusion", CONTROL), ("word fusion", "EuroLLM-9B"), ("mapping", "SlovenianGPT")]
    for g, keep in groups.items():
        draws = bootstrap([dict(errors=S[n]) for n in names], keep=keep)
        per = {n: [100 * S[n][c][keep[c]].sum() / WORDS[c][keep[c]].sum() for c in TESTS] for n in names}
        rows += [dict(group=g, system=n, utterances=sum(int(keep[c].sum()) for c in TESTS), mean=np.mean(per[n]), without_fleurs=np.mean([v for c, v in zip(TESTS, per[n]) if c != "FLEURS"]), **dict(zip(TESTS, per[n]))) for n in names]
        for a, b in lead:
            d = draws[names.index(a)] - draws[names.index(b)]
            pairs.append(dict(group=g, system=a, against=b, difference=np.mean(per[a]) - np.mean(per[b]), low=interval(d)[0], high=interval(d)[1]))
    pd.DataFrame(rows).to_csv(OUT / "unseen.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "unseen_pairs.csv", index=False)

    enough = lambda c, g: WORDS[c][G[c] == g].sum() >= 800  # noqa: E731
    four, five = [c for c in TESTS if enough(c, "verbatim") and enough(c, "clean")], [c for c in TESTS if enough(c, "partial") and enough(c, "clean")]
    scorers = [CONTROL, *compare.ADAPTED, *dict.fromkeys(compare.PARENTS.values())]
    point, draw = {}, {}  # [test set][scorer] = gains on verbatim, partial and clean sentences, and the share of the verbatim and partial errors
    for c in TESTS:
        masks = [G[c] == g for g in ("verbatim", "partial", "clean")]
        columns = [e[c] * m for e in (base, *(S[s] for s in scorers)) for m in masks] + [WORDS[c]]
        for store, x in ((point, np.array([[v.sum() for v in columns]], float)), (draw, sums(c, columns))):
            t = x[:, :-1].reshape(len(x), len(scorers) + 1, 3)
            with np.errstate(divide="ignore", invalid="ignore"):
                store[c] = 1 - t[:, 1:] / t[:, :1], 100 * t[:, 0, :2] / x[:, -1:] / len(TESTS)
    rows = []
    for s in compare.ADAPTED:
        i, k, p = scorers.index(s), 0, scorers.index(compare.PARENTS[s])

        def value(store, how):
            total = 0
            for c in four:
                g, share = store[c]
                extra, control = g[:, i, 0] - g[:, i, 2], g[:, k, 0] - g[:, k, 2]
                v = {"control": extra - control, "clipped": np.maximum(extra - control, 0), "partial": np.maximum(extra - control, 0), "parent": extra - (g[:, p, 0] - g[:, p, 2]), "none": extra, "ratio": g[:, i, 0] - g[:, i, 2] * g[:, k, 0] / g[:, k, 2]}[how]
                total = total + v * share[:, 0]
            if how == "partial":
                for c in five:
                    g, share = store[c]
                    total = total + np.maximum((g[:, i, 1] - g[:, i, 2]) - (g[:, k, 1] - g[:, k, 2]), 0) * share[:, 1]
            return total

        for how in ("control", "clipped", "parent", "none", "ratio", "partial"):
            rows.append(dict(scorer=s, assumption=how, value=float(value(point, how)[0]), low=interval(value(draw, how))[0], high=interval(value(draw, how))[1]))
    memory = pd.DataFrame(rows)
    memory.to_csv(OUT / "memory.csv", index=False)

    rows = []
    for c in four:
        lists = pd.read_parquet(HERE / "lists/plain_clean.parquet", columns=["utt", "errors"], filters=[("set", "==", c), ("rank", "<", 100)])
        oracle = lists.groupby("utt").errors.min().to_numpy()
        v, n = G[c] == "verbatim", G[c] == "clean"
        x = sums(c, [e * m for m in (v, n) for e in (base[c], S["SlovenianGPT"][c], WORDS[c])]).astype(float)
        gain = [100 * (x[:, k] - x[:, k + 1]) / x[:, k + 2] for k in (0, 3)]
        row = dict(corpus=c)
        for name, m, g in (("verbatim", v, gain[0]), ("not_found", n, gain[1])):
            w = WORDS[c][m].sum()
            row |= {f"start_{name}": 100 * base[c][m].sum() / w, f"oracle_{name}": 100 * oracle[m].sum() / w, f"rescored_{name}": 100 * S["SlovenianGPT"][c][m].sum() / w}
            row |= {f"gain_{name}": row[f"start_{name}"] - row[f"rescored_{name}"], f"gain_{name}_low": interval(g)[0], f"gain_{name}_high": interval(g)[1]}
        rows.append(row | dict(difference=row["gain_verbatim"] - row["gain_not_found"], low=interval(gain[0] - gain[1])[0], high=interval(gain[0] - gain[1])[1]))
    pd.DataFrame(rows).to_csv(OUT / "points.csv", index=False)

    rows, kind = [], {}
    for c in four:
        if c == "ARTUR":
            path = [json.loads(line)["audio_filepath"] for line in open(MANIFESTS[c], encoding="utf-8")]
            kind[c] = np.array([{"B": "read", "J": "public", "N": "non-public", "P": "parliament"}[p.split("/Artur-")[1][0]] for p in path])
        else:
            kind[c] = np.full(len(WORDS[c]), {"CV": "read", "GVL": "lectures", "VoxPopuli": "parliament"}[c])
        for speech in dict.fromkeys(kind[c]):
            for lo, hi in ((5, 7), (8, 12), (13, 20), (21, 999)):
                m = (kind[c] == speech) & (WORDS[c] >= lo) & (WORDS[c] <= hi)
                v, n = m & (G[c] == "verbatim"), m & (G[c] == "clean")
                if min(WORDS[c][v].sum(), WORDS[c][n].sum()) < 800:
                    rows.append(dict(corpus=c, speech=speech, words=f"{lo} to {hi}", verbatim=int(v.sum()), not_found=int(n.sum())))
                    continue
                gains = {s: [100 * (1 - S[s][c][x].sum() / base[c][x].sum()) for x in (v, n)] for s in ("SlovenianGPT", CONTROL)}
                rows.append(dict(corpus=c, speech=speech, words=f"{lo} to {hi}", verbatim=int(v.sum()), not_found=int(n.sum()), start_verbatim=100 * base[c][v].sum() / WORDS[c][v].sum(), start_not_found=100 * base[c][n].sum() / WORDS[c][n].sum(),
                                 gain_verbatim=gains["SlovenianGPT"][0], gain_not_found=gains["SlovenianGPT"][1], control_verbatim=gains[CONTROL][0], control_not_found=gains[CONTROL][1]))
    matched = pd.DataFrame(rows)
    matched.to_csv(OUT / "matched.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(pd.DataFrame(pairs).round(3).to_string(index=False), "\n", memory.round(3).to_string(index=False), "\n", matched.round(1).to_string(index=False))
