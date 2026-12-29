"""WER of the main methods by kind of speech in the ARTUR test set (folder names: B read, J public, N non-public, P parliament).
Usage: artur_kinds.py        needs results/tables/chosen.pkl from evaluate.py; writes results/tables/artur_kinds.csv"""
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import WORDS, refs
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
NAMES = {"B": "read", "J": "public", "N": "non-public", "P": "parliament"}
kind = np.array([NAMES[re.search(r"/Artur-([BJNP])/", json.loads(line)["audio_filepath"])[1]] for line in open(MANIFESTS["ARTUR"], encoding="utf-8")])
length = np.array([len(r.split()) for r in refs("ARTUR")])
rows = []
for c in pickle.load(open(HERE / "results/tables/chosen.pkl", "rb")):
    e = c["errors"]["ARTUR"]
    row = {"method": c["method"], **{k: 100 * e[kind == k].sum() / WORDS["ARTUR"][kind == k].sum() for k in NAMES.values()}}
    row["short (under 5 words)"], row["longer"] = (100 * e[m].sum() / WORDS["ARTUR"][m].sum() for m in (length < 5, length >= 5))
    rows.append(row)
table = pd.DataFrame(rows)
table.to_csv(HERE / "results/tables/artur_kinds.csv", index=False)
print({k: (int((kind == k).sum()), int(WORDS["ARTUR"][kind == k].sum())) for k in NAMES.values()}, "utterances, words")
print(table.round(2).to_string(index=False))
