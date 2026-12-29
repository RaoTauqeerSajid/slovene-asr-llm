"""Step 7, results: does the gain of the LLMs remain on sentences that do not occur in large Slovene corpora?

For every scorer with finished rescoring (N = 100, plain lists):
  * WER on the "clean" test utterances (groups from overlap_groups.py, view "any") and on the verbatim ones,
  * the relative reduction against the recogniser alone, with a paired cluster bootstrap over the clean utterances,
  * for SlovenianGPT, the same with alpha and beta chosen on the clean part of the development set only, because 73 % of its longer
    references occur verbatim in the corpora.

Usage: overlap_results.py        prints the tables and writes results/tables/overlap.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, bootstrap, first_pass, interval
from tune import choose, load_scores, matrices, search

HERE = Path(__file__).resolve().parents[1]
GROUPS = pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"]
N = 100


def clean_tuned(scorer):
    """alpha and beta from clean development utterances only, applied to the test sets."""
    frame = pd.read_parquet(HERE / "lists/plain_clean.parquet")
    keep = GROUPS["ARTUR-dev"] == "clean"
    dev = tuple(m[keep] for m in matrices(frame[frame["set"] == "ARTUR-dev"], load_scores("plain", scorer, "ARTUR-dev"), N))
    _, a, b = search(dev)
    return scorer, a, b, {c: choose(matrices(frame[frame["set"] == c], load_scores("plain", scorer, c), N), a, b) for c in TESTS}


def wer(errors, group):
    out = []
    for c in TESTS:
        mask = GROUPS[c] == group
        out.append(100 * errors[c][mask].sum() / WORDS[c][mask].sum() if WORDS[c][mask].sum() > 500 else np.nan)
    return out


if __name__ == "__main__":
    scorers = [f.stem.split("__")[1] for f in sorted((HERE / "results/rescoring").glob("plain__*.pkl"))]
    base = first_pass("plain", "", "")["errors"]
    systems = {"ASR alone": base, "ASR + 4-gram": first_pass("4gram", "", "")["errors"]}
    for s in scorers:
        r = pickle.load(open(HERE / f"results/rescoring/plain__{s}.pkl", "rb"))[N]
        systems[s] = {c: r["errors"][c] for c in TESTS}
    for file in sorted((HERE / "results/rescoring_combined").glob("*+Words-all.pkl")):  # LLM and n-gram model together
        systems[file.stem.replace("+", " + ")] = {c: e for c, e in pickle.load(open(file, "rb"))["errors"].items() if c in TESTS}
    s, a, b, errors = clean_tuned("SlovenianGPT")
    systems[f"{s} (clean dev: {a:.2f}, {b:.2f})"] = errors
    keep = {c: GROUPS[c] == "clean" for c in TESTS}
    names = list(systems)
    draws = bootstrap([dict(errors=systems[n]) for n in names], keep=keep)
    everything = {c: 100 * base[c].sum() / WORDS[c].sum() for c in TESTS}
    rows = []
    for i, n in enumerate(names):
        clean, verbatim = wer(systems[n], "clean"), wer(systems[n], "verbatim")
        full = np.mean([100 * systems[n][c].sum() / WORDS[c].sum() for c in TESTS])
        lo, hi = interval(100 * (draws[i] / draws[0] - 1))
        rows.append(dict(system=n, all_mean=full, all_change=100 * (full / np.mean(list(everything.values())) - 1), clean_mean=np.mean(clean),
                         clean_change=100 * (np.mean(clean) / np.mean(wer(base, "clean")) - 1), low=lo, high=hi, **{f"clean {c}": v for c, v in zip(TESTS, clean)},
                         **{f"verbatim {c}": v for c, v in zip(TESTS, verbatim) if not np.isnan(v)}))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "results/tables/overlap.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 45)
    print(table[[c for c in table if not c.startswith("verbatim")]].round(2).to_string(index=False))
    print(table[["system"] + [c for c in table if c.startswith("verbatim")]].round(2).to_string(index=False))
