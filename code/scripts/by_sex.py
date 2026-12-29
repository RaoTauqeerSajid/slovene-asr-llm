"""Does rescoring help female and male speakers equally? WER of the recogniser and after rescoring with a causal LLM (plain lists, N = 100).

The label is the one in the metadata of each corpus, which distinguishes female and male only (work/speakers/):
  ARTUR 1.0        Artur-?-Speakers.tsv from http://hdl.handle.net/11356/1772 (column Gender)
  FLEURS           data/sl_si/*.tsv of the dataset google/fleurs (last column)
  Gos VideoLectures 4.2   GosVL-speakers.tsv of the corpus (column SEX); our files number the speakers differently, so the speaker of an utterance is
                          the one who speaks at this time in the published transcription (Gos 2.0, work/gos2/Gos.TEI.zip)
  Sofes 1.0        last letter of the speaker code in the folder names
  VoxPopuli        annotation file asr_sl.tsv.gz (column gender)
Our Common Voice files carry no such information.

Usage: by_sex.py [scorer]        writes results/tables/by_sex.csv (intervals: cluster bootstrap, 100,000 draws)"""
import csv
import gzip
import json
import pickle
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from evaluate import WORDS, clusters, first_pass, interval
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
S = HERE / "work/speakers"
DRAWS = 100_000


def rows(corpus):
    return [json.loads(line) for line in open(MANIFESTS[corpus], encoding="utf-8")]


def labels(corpus):
    """'f', 'm' or '' for every utterance of a test set."""
    entries = rows(corpus)
    if corpus == "ARTUR":
        sex = {}
        for kind in "BJNP":
            for r in csv.reader(open(S / f"Artur-{kind}-Speakers.tsv", encoding="utf-8-sig"), delimiter="\t"):
                sex.setdefault(r[0], set()).add(r[2][:1].lower())
        assert all(len(v) == 1 for v in sex.values())
        keys = [f"Artur-{re.search(r'/Artur-([BJNP])/', e['audio_filepath'])[1]}-G{e['speaker'].split(':')[1]}" for e in entries]
        found = ["".join(sex.get(k, "")) for k in keys]
    elif corpus == "FLEURS":
        sex = {r[1]: r[-1][:1].lower() for part in ("train", "dev", "test") for r in csv.reader(open(S / f"fleurs_{part}.tsv", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE)}
        found = [sex.get(e["audio_filepath"].split("/")[-1], "") for e in entries]
    elif corpus == "GVL":
        table = csv.DictReader(open(HERE.parents[1] / "datasets/GVL/v4.2/transcript/GosVL.TEI/GosVL-speakers.tsv", encoding="utf-8"), delimiter="\t")
        sex, turns = {(r["TEXT"], r["ID"]): r["SEX"].lower() for r in table}, {}
        with zipfile.ZipFile(HERE / "work/gos2/Gos.TEI.zip") as z:
            for name in z.namelist():
                if "/GosVL/" in name and name.endswith(".xml"):
                    tree = etree.fromstring(z.read(name))
                    at = {"#" + w.get("{http://www.w3.org/XML/1998/namespace}id"): float(w.get("interval", 0)) for w in tree.iter("{*}when")}
                    turns[Path(name).stem] = [(at[u.get("start")], at[u.get("end")], u.get("who").lstrip("#")) for u in tree.iter("{*}u") if u.get("who")]
        found = []
        for e in entries:
            lecture, start = e["audio_filepath"].split("/")[-2], float(Path(e["audio_filepath"]).stem.split("_")[-1])
            who = {p for a, b, p in turns[lecture] if a - 0.0015 <= start and start + e["duration"] <= b + 0.0015}
            found.append(sex.get((lecture, who.pop()), "") if len(who) == 1 else "")
    elif corpus == "Sofes":
        found = [e["audio_filepath"].split("/")[-2][-1] for e in entries]
    elif corpus == "VoxPopuli":
        with gzip.open(S / "asr_sl.tsv.gz", "rt", encoding="utf-8") as f:
            sex = {r["id_"]: r["gender"][:1].lower() for r in csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE)}
        found = [sex.get(i, "") for i in pd.read_csv(HERE / "lists/voxpopuli_speakers.csv").id]
    return np.array([x if x in ("f", "m") else "" for x in found])


if __name__ == "__main__":
    scorer = sys.argv[1] if len(sys.argv) > 1 else "SlovenianGPT"
    base = first_pass("plain", "", "")["errors"]
    after = pickle.load(open(HERE / f"results/rescoring/plain__{scorer}.pkl", "rb"))[100]["errors"]
    out, total = [], {}
    for i, c in enumerate(("ARTUR", "FLEURS", "GVL", "Sofes", "VoxPopuli")):
        sex, g = labels(c), clusters(c)
        k = g.max() + 1
        weight = np.random.default_rng([0, i]).multinomial(k, np.full(k, 1 / k), size=DRAWS)
        change = {}
        for s in "fm":
            m = sex == s
            parts = [v * m for v in (WORDS[c], base[c], after[c])]
            w, e0, e1 = (x.sum() for x in parts)
            dw, d0, d1 = (weight @ np.bincount(g, x, k) for x in parts)
            change[s] = 100 * (d1 / d0 - 1)
            for name, value in (("alone", 100 * d0 / dw), ("rescored", 100 * d1 / dw)):
                total.setdefault((s, name), []).append(value)
            lo, hi = interval(change[s])
            speakers = len(np.unique(g[m]))  # resampled groups: speakers, lectures (GVL) or sentences (FLEURS)
            out.append(dict(corpus=c, sex=s, utterances=int(m.sum()), speakers=speakers, words=int(w), alone=100 * e0 / w, rescored=100 * e1 / w, change=100 * (e1 / e0 - 1), low=lo, high=hi, unknown=int((sex == "").sum())))
        lo, hi = interval(change["f"] - change["m"])
        out.append(dict(corpus=c, sex="f - m", change=out[-2]["change"] - out[-1]["change"], low=lo, high=hi))
    mean = {k: np.mean(v, 0) for k, v in total.items()}
    table = pd.DataFrame(out)
    for s in "fm":
        t = table[table.sex == s]
        lo, hi = interval(100 * (mean[s, "rescored"] / mean[s, "alone"] - 1))
        out.append(dict(corpus="mean", sex=s, utterances=t.utterances.sum(), words=t.words.sum(), alone=t.alone.mean(), rescored=t.rescored.mean(), change=100 * (t.rescored.mean() / t.alone.mean() - 1), low=lo, high=hi))
    lo, hi = interval(100 * (mean["f", "rescored"] / mean["f", "alone"] - mean["m", "rescored"] / mean["m", "alone"]))
    out.append(dict(corpus="mean", sex="f - m", change=out[-2]["change"] - out[-1]["change"], low=lo, high=hi))
    table = pd.DataFrame(out)
    table.to_csv(HERE / "results/tables/by_sex.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(2).to_string(index=False))
