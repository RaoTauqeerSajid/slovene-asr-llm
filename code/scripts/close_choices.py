"""How sure are the choices on the development set? The speakers of ARTUR dev are resampled 10,000 times. For every method: how often would each configuration
have had the lowest WER, and what is the mean WER of the configurations on the test sets, weighted with these shares?

Usage: close_choices.py        after evaluate.py; writes results/tables/close_choices.csv"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, everything
from make_lists import MANIFESTS
from scoring import artur_speaker

HERE = Path(__file__).resolve().parents[1]
DRAWS = 10_000

if __name__ == "__main__":
    entries = [json.loads(line) for line in open(MANIFESTS["ARTUR-dev"], encoding="utf-8")]
    group = pd.factorize(pd.Series([artur_speaker(e) for e in entries]))[0]
    k = group.max() + 1
    draw = np.random.default_rng(0).multinomial(k, np.full(k, 1 / k), size=DRAWS)
    words = draw @ np.bincount(group, WORDS["ARTUR-dev"], k)
    rows, by_method = [], {}
    short = [(f.stem[7:-10], pickle.load(open(f, "rb"))) for f in sorted((HERE / "results/rescoring_combined_n10").glob("words__*+Words-all.pkl"))]  # rescoring of ten hypotheses of the word 4-gram fusion
    short = [dict(method="ASR + word 4-gram + causal rescoring", label=f"{k}+Words-all, N=10", dev_wer=r["dev_wer"], errors={c: r["errors"][c] for c in TESTS}, dev_errors=r["errors"]["ARTUR-dev"]) for k, r in short]
    for c in (*everything(), *short):
        if "dev_errors" in c:
            by_method.setdefault(c["method"], []).append(c)
    for method, configs in by_method.items():
        value = np.stack([100 * (draw @ np.bincount(group, c["dev_errors"], k)) / words for c in configs])
        share = 100 * np.bincount(value.argmin(0), minlength=len(configs)) / DRAWS
        order = np.argsort([c["dev_wer"] for c in configs])
        best = order[0]
        for rank, i in enumerate(order):
            c, d = configs[i], value[i] - value[best]
            if rank < 5 or share[i] >= 1:
                test = np.mean([100 * c["errors"][x].sum() / WORDS[x].sum() for x in TESTS]) if set(c["errors"]) >= set(TESTS) else np.nan
                rows.append(dict(method=method, rank=rank + 1, configuration=c["label"], dev=c["dev_wer"], behind=c["dev_wer"] - configs[best]["dev_wer"], low=np.percentile(d, 2.5), high=np.percentile(d, 97.5), chosen_in=share[i], mean=test))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/close_choices.csv", index=False)
    pd.set_option("display.width", 220, "display.max_colwidth", 60)
    print(k, "speakers\n", t.round(3).to_string(index=False))
