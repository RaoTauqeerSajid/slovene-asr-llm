"""The training, development and test split of ARTUR, and what each model of the paper was trained on.

Counts utterances, hours and words, and the share of the development and test utterances whose speaker or recording also occurs in the training
split. No audio file occurs in two splits. A speaker is a person, not a speaker code (scoring.artur_speaker). Usage: artur_splits.py        writes results/tables/artur_splits.csv"""
import json
import re
from pathlib import Path

import pandas as pd

from make_lists import DATA, MANIFESTS
from scoring import artur_speaker, clean

HERE = Path(__file__).resolve().parents[1]
FOLDER = DATA / "artur/v1.0/nemo"
NAMES = {"B": "read", "J": "public", "N": "non-public", "P": "parliament"}
load = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]  # noqa: E731
splits = {"training": load(FOLDER / "train.nemo"), "development": load(MANIFESTS["ARTUR-dev"]), "test": load(MANIFESTS["ARTUR"]),
          "training of the mapping and speech models": load(FOLDER / "clean/train.nemo"), "validation of the speech model": load(FOLDER / "clean/val.nemo")}
file = lambda e: e["audio_filepath"].split("artur.s.wav/")[-1]  # noqa: E731
train = splits["training"]
files, speakers, recordings, texts = ({f(e) for e in train} for f in (file, artur_speaker, lambda e: file(e).rsplit("/", 1)[0], lambda e: clean(e["text"])))
rows = []
for name, s in splits.items():
    kinds = pd.Series([NAMES[re.search(r"Artur-([BJNP])/", file(e))[1]] for e in s]).value_counts(normalize=True)
    long = [e for e in s if len(clean(e["text"]).split()) >= 5]
    d = [e["duration"] for e in s]
    rows.append(dict(split=name, utterances=len(s), hours=sum(d) / 3600, words=sum(len(clean(e["text"]).split()) for e in s), shortest=min(d), longest=max(d), speakers=len({artur_speaker(e) for e in s if "speaker" in e}),
                     same_file=sum(file(e) in files for e in s), speaker_in_training=100 * sum("speaker" in e and artur_speaker(e) in speakers for e in s) / len(s),
                     recording_in_training=100 * sum(file(e).rsplit("/", 1)[0] in recordings for e in s) / len(s),
                     sentence_in_training=100 * sum(clean(e["text"]) in texts for e in long) / len(long), over_15_s=100 * sum(x > 15 for x in d) / len(d), **{k: 100 * kinds.get(k, 0) for k in NAMES.values()}))
dev, test = ({file(e) for e in splits[n]} for n in ("development", "test"))
print("files in both development and test:", len(dev & test), "| speakers in both:", len({artur_speaker(e) for e in splits["development"]} & {artur_speaker(e) for e in splits["test"]}))
print("files of the clean training list in dev or test:", len({file(e) for e in splits["training of the mapping and speech models"]} & (dev | test)),
      "| of its validation list in dev:", len({file(e) for e in splits["validation of the speech model"]} & dev), "in test:", len({file(e) for e in splits["validation of the speech model"]} & test))
new = [e for e in splits["test"] if artur_speaker(e) not in speakers]
task = lambda e: re.search(r"/Artur-[BJNP]-([^/]+)/", e["audio_filepath"])[1]  # noqa: E731
print("test utterances of speakers who are not in training:", len(new), "speakers", len({artur_speaker(e) for e in new}), pd.Series([task(e) for e in new]).value_counts().to_dict())
print("other test utterances of the same task:", sum(task(e) == task(new[0]) and artur_speaker(e) in speakers for e in splits["test"]))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/artur_splits.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(t.round(1).T.to_string())
