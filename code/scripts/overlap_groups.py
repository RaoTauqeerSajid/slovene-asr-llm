"""Step 7: put every test utterance in an overlap group, from results/overlap/overlap.tsv (the text collection) and overlap_gos2.tsv
(the published spoken corpus Gos 2.0, see gos2_text.py; the collection holds only a third of it).

  verbatim   the whole reference (5+ words) occurs word for word in a large Slovene corpus
  partial    at least one 8-word sequence of it occurs
  clean      neither, 5+ words
  short      under 5 words: matches are not informative, so these are never called clean

Two views are written: against every corpus we hold ("any") and against metaFida and KAS only ("gams"), which the GaMS model
cards name as training data. The training data of SlovenianGPT, EuroLLM, Gemma and Llama are not published as a list, so for
them "any" is the relevant, cautious view.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
refs = pd.read_csv(HERE / "work/refs.tsv", sep="\t", header=None, names=["id", "text"], quoting=3, keep_default_na=False)
refs[["set", "utt"]] = refs.id.str.rsplit(":", n=1, expand=True)
refs["words"] = refs.text.str.split().str.len()
hits = pd.concat([pd.read_csv(HERE / f"results/overlap/{f}.tsv", sep="\t") for f in ("overlap", "overlap_gos2")])
groups = {}
for view, rows in {"any": hits, "gams": hits[hits.source.str.startswith(("metafida/", "gos2_", "kas_"))]}.items():
    full, part = set(rows[rows.full == 1].id), set(rows[rows.grams_found > 0].id)
    refs[view] = np.select([refs.words < 5, refs.id.isin(full), refs.id.isin(part)], ["short", "verbatim", "partial"], "clean")
    groups[view] = {c: g.sort_values("utt", key=lambda s: s.astype(int))[view].to_numpy() for c, g in refs.groupby("set", sort=False)}
    print(view, "\n", pd.crosstab(refs["set"], refs[view]).to_string())
pickle.dump(groups, open(HERE / "results/overlap/groups.pkl", "wb"))
