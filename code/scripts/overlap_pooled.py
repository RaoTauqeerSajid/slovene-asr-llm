"""Do the LLMs gain more on test sentences that occur word for word in Slovene text than on sentences that were not found, and could that be memory?

The gain is the relative reduction of WER. "extra" is the gain on the verbatim sentences minus the gain on those that were not found, averaged over the
test sets that have at least 800 words in both groups (overlap_groups.py). It is compared with
  * the control, the word 4-gram model from whose training text the sentences were removed (a model without memory of them), and
  * the parent model, which did not see the additional Slovene text.
"most_from_memory" expresses the extra gain beyond the control in points of the mean WER, as if all of it were memory. "gain_not_found" is the gain in
points on the sentences that were not found. p-values: two-sided, from the same draws, with Holm's correction within each kind of comparison. Other assumptions about memory: unseen.py.

Usage: overlap_pooled.py        writes results/tables/overlap_pooled.csv (cluster bootstrap, 100,000 draws)"""
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, first_pass, interval, sums
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
CONTROL = "Words-all"
PARENTS = {"GaMS-1B": "OPT-1.3B", "GaMS-2B": "Gemma-2-2B", "SlovenianGPT": "Mistral-7B", "GaMS-9B": "Gemma-2-9B", "GaMS3-12B": "Gemma-3-12B", "GaMS-27B": "Gemma-2-27B"}
GROUPS = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
_file = lambda s: HERE / f"results/rescoring/plain__{s}.pkl"  # noqa: E731
SCORERS = [CONTROL] + [s for p in PARENTS.items() for s in p if _file(s).exists()] + [s for s in ("Llama-3.1-8B", "EuroLLM-9B", "Gemma-3-27B", "Llama-3.1-70B") if _file(s).exists()]


def parliament(corpus):
    if corpus == "ARTUR":
        return np.array(["/Artur-P/" in json.loads(line)["audio_filepath"] for line in open(MANIFESTS[corpus], encoding="utf-8")])
    return np.full(len(WORDS[corpus]), corpus == "VoxPopuli")


KINDS = {"all": lambda c: WORDS[c] >= 5, "5 to 7 words": lambda c: (WORDS[c] >= 5) & (WORDS[c] <= 7), "8 or more words": lambda c: WORDS[c] >= 8, "parliament": parliament}


def one_set(job):
    """{(kind, scorer): (extra gain, its draws)} for one test set, and the numbers for the size of the effect."""
    corpus, errors = job
    names = list(errors)
    masks = {(k, g): f(corpus) & (GROUPS[corpus] == g) for k, f in KINDS.items() for g in ("verbatim", "clean")}
    usable = [k for k in KINDS if min(WORDS[corpus][masks[k, g]].sum() for g in ("verbatim", "clean")) >= 800]
    columns = [errors[s] * masks[k, g] for k in usable for g in ("verbatim", "clean") for s in names]
    x = sums(corpus, columns).reshape(-1, len(usable), 2, len(names)) if usable else None
    out = {}
    for i, k in enumerate(usable):
        point = np.array([[errors[s][masks[k, g]].sum() for s in names] for g in ("verbatim", "clean")], float)
        gain, draws = 100 * (1 - point / point[:, :1]), 100 * (1 - x[:, i] / x[:, i, :, :1])
        for j, s in enumerate(names[1:], 1):
            out[k, s] = gain[0, j] - gain[1, j], (draws[:, 0, j] - draws[:, 1, j]).astype(np.float32)
    return corpus, out


def test(value, draws):
    lo, hi = interval(draws)
    return dict(value=value, low=lo, high=hi, p=min(1.0, 2 * (min((draws <= 0).sum(), (draws >= 0).sum()) + 1) / (len(draws) + 1)))


if __name__ == "__main__":
    systems = {"": first_pass("plain", "", "")["errors"], **{s: pickle.load(open(_file(s), "rb"))[100]["errors"] for s in SCORERS}}
    with ProcessPoolExecutor(3) as pool:
        parts = dict(pool.map(one_set, [(c, {s: e[c] for s, e in systems.items()}) for c in TESTS]))
    rows = []
    for kind, group in (*((k, k) for k in KINDS), ("all without CV", "all")):  # Common Voice has no speaker labels, so its intervals are the least reliable
        sets = [c for c in TESTS if (group, CONTROL) in parts[c] and not (c == "CV" and kind != group)]
        mean = {s: (np.mean([parts[c][group, s][0] for c in sets]), np.mean([parts[c][group, s][1] for c in sets], 0)) for s in SCORERS}
        for s in SCORERS:
            compare = {"own": (0, 0)} | ({} if s == CONTROL else {"beyond the control": mean[CONTROL]}) | ({"beyond the parent": mean[PARENTS[s]]} if PARENTS.get(s) in mean else {})
            for name, (v, d) in compare.items():
                rows.append(dict(sentences=kind, sets=", ".join(sets), scorer=s, extra=name, **test(mean[s][0] - v, mean[s][1] - d)))
    t = pd.DataFrame(rows)
    for (kind, name), g in t.groupby(["sentences", "extra"]):  # Holm
        g = g.sort_values("p")
        t.loc[g.index, "holm"] = np.minimum(1, np.maximum.accumulate(g.p.to_numpy() * np.arange(len(g), 0, -1)))
    base = systems[""]
    for s in SCORERS[1:]:
        e, most, spread = systems[s], 0, 0
        for c in TESTS:
            if ("all", s) in parts[c]:
                v = GROUPS[c] == "verbatim"
                share = base[c][v].sum() / WORDS[c].sum() / len(TESTS)
                most += (parts[c]["all", s][0] - parts[c]["all", CONTROL][0]) * share
                spread = spread + (parts[c]["all", s][1] - parts[c]["all", CONTROL][1]) * share
        found = [100 * (base[c] - e[c])[m].sum() / WORDS[c][m].sum() for c in TESTS for m in [GROUPS[c] == "clean"]]
        i = t.index[(t.sentences == "all") & (t.scorer == s) & (t.extra == "beyond the control")]
        t.loc[i, ["gain", "most_from_memory", "gain_not_found", "memory_low", "memory_high"]] = [np.mean([100 * (base[c] - e[c]).sum() / WORDS[c].sum() for c in TESTS]), most, np.mean(found), *interval(spread)]
    t.to_csv(HERE / "results/tables/overlap_pooled.csv", index=False)
    pd.set_option("display.width", 220)
    t["interval"] = [f"{r.value:5.1f} [{r.low:.1f}, {r.high:.1f}]" for r in t.itertuples()]
    print(t.pivot(index=["sentences", "scorer"], columns="extra", values="interval").fillna("").to_string())
    print(t[t.extra != "own"][["sentences", "scorer", "extra", "p", "holm"]][lambda x: x.sentences == "all"].round(4).to_string(index=False))
    print(t[t.gain.notna()][["scorer", "gain", "most_from_memory", "gain_not_found"]].round(3).to_string(index=False))
