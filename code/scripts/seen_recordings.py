"""Two additional questions. (1) ARTUR test set: WER in recordings of which other parts belong to the training split, and in the others. (2) Words of the references that the word 4-gram model does not know.
Usage: seen_recordings.py        needs models/words_full.binary (33 GB, mapped into memory); writes results/tables/{seen_recordings,unknown_words}.csv"""
import json
from pathlib import Path

import kenlm
import numpy as np
import pandas as pd

from compare import load
from evaluate import WORDS
from make_lists import DATA, MANIFESTS
from scoring import clean

HERE = Path(__file__).resolve().parents[1]
T = HERE / "results/tables"
recording = lambda line: json.loads(line)["audio_filepath"].split("artur.s.wav/")[-1].rsplit("/", 1)[0]  # noqa: E731
train = {recording(x) for x in open(DATA / "artur/v1.0/nemo/train.nemo", encoding="utf-8")}
seen, words, systems, rows = np.array([recording(x) in train for x in open(MANIFESTS["ARTUR"], encoding="utf-8")]), WORDS["ARTUR"], load(), []
for s in ("recogniser", "subword fusion", "word fusion", "SlovenianGPT", "correction", "selection", "mapping", "speech", "word fusion + SlovenianGPT"):
    e, first = systems[s]["ARTUR"], systems["recogniser"]["ARTUR"]
    rows.append(dict(system=s) | {f"{k}_{c}": v for k, m in (("seen", seen), ("other", ~seen)) for c, v in (("utterances", m.sum()), ("wer", 100 * e[m].sum() / words[m].sum()), ("change", 100 * (e[m].sum() / first[m].sum() - 1)))})
t = pd.DataFrame(rows)
t.to_csv(T / "seen_recordings.csv", index=False)
model, rows = kenlm.Model(str(HERE / "models/words_full.binary")), []
for c, f in (MANIFESTS | {"ROG-dialog": HERE / "work/round4/rogroot/data/rog.nemo"}).items():
    w = [x for line in open(f, encoding="utf-8") for x in clean(json.loads(line)["text"]).split()]
    rows.append(dict(corpus=c, words=len(w), unknown=sum(x not in model for x in w)))
u = pd.DataFrame(rows).assign(share=lambda x: 100 * x.unknown / x.words)
u.to_csv(T / "unknown_words.csv", index=False)
print(t.round(2).to_string(index=False), "\n", u.round(3).to_string(index=False))
