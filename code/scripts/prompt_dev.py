"""Development WER of every prompting configuration, with and without the safety rule (evaluate.guard).
Usage: prompt_dev.py [+]        with "+" only the prompts in English or with probabilities, beside the original prompt; writes results/tables/prompting_dev.csv"""
import sys
from pathlib import Path

import pandas as pd

from evaluate import prompting

HERE = Path(__file__).resolve().parents[1]
rows = []
for c in prompting():
    model, *kind, n = c["label"].split(", ")
    rows.append(dict(model=model, kind=kind[0] if kind else ("h2t" if c["method"] == "H2T mapping" else "selection"), n=int(n[2:]), dev_raw=c["dev_raw"], dev=c["dev_wer"], replaced=c["replaced"].get("ARTUR-dev", 0), test_sets=len(c["errors"])))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/prompting_dev.csv", index=False)
if "+" in sys.argv:
    t = t[t.n == 10].assign(prompt=t.kind.str.split("+").str[0], variant=t.kind.str.split("+", n=1).str[1].fillna("original"))
    models = t[t.variant != "original"].model.unique()
    print(t[t.model.isin(models)].pivot(index=["model", "prompt"], columns="variant", values="dev").round(3).to_string())
else:
    print(t.sort_values(["kind", "dev"]).round(3).to_string(index=False))
