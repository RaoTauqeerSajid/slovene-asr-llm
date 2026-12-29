"""Is the training list of the recogniser our ARTUR training split? Its documentation gives the number and the length of the recordings used for training
(509,013; 630.38 h) and validation (13,353; 16.48 h). This program looks for a simple rule that gives both numbers from our lists.
Usage: recogniser_lists.py        reads only"""
import itertools
import json
import re

import numpy as np

D = "$BASE/datasets/artur/v1.0/nemo/"
GOAL = {"dev": (13353, 16.48), "train": (509013, 630.38)}
TAG = re.compile(r"<[^>]*>")


def table(split):
    e = [json.loads(line) for line in open(D + split + ".nemo", encoding="utf-8")]
    text = [x["text"] for x in e]
    plain = [" ".join(TAG.sub(" ", t).split()) for t in text]
    d = np.array([x["duration"] for x in e])
    w, wt, c, ct = (np.array([f(t) for t in s]) for f, s in ((lambda t: len(t.split()), plain), (lambda t: len(t.split()), text), (len, plain), (len, text)))
    p = {"all": np.ones(len(e), bool)}
    for n in (1, 2, 3):
        p[f"words>={n}"], p[f"words with tags>={n}"] = w >= n, wt >= n
    for n in range(2, 13):
        p[f"characters>={n}"], p[f"characters with tags>={n}"] = c >= n, ct >= n
    for lo in (0.5, 0.8, 1.0, 1.2, 1.5):
        p[f"seconds>={lo}"], p[f"seconds>{lo}"] = d >= lo, d > lo
    for hi in (15, 16, 16.7, 17, 18, 20):
        p[f"seconds<={hi}"] = d <= hi
    for t in sorted({m for x in text for m in TAG.findall(x)}):
        p[f"no {t}"] = np.array([t not in x for x in text])
        p[f"not only {t}"] = np.array([x.replace(t, " ").strip() != "" for x in text])
    letters = {ch for x in plain for ch in x} - set(" abcčdefghijklmnoprsštuvzž")
    p["Slovene letters only"] = np.array([not (set(x) & letters) for x in plain])
    p["no q w x y"] = np.array([not (set(x) & set("qwxy")) for x in plain])
    p["letters of the vocabulary"] = np.array([not (set(x) - set(" abcčćdđefghijklmnopqrsštuvwxyzž")) for x in plain])
    for r in (0.02, 0.03, 0.04, 0.05, 0.3, 0.4, 0.5):
        p[f"seconds per character >{r}"], p[f"seconds per character <{r}"] = d > r * np.maximum(c, 1), d < r * np.maximum(c, 1)
    return d, p


d, p = table("dev")
hits, near = [], []
for r in (1, 2, 3):
    for names in itertools.combinations(p, r):
        k = np.logical_and.reduce([p[n] for n in names])
        n = int(k.sum())
        if n == GOAL["dev"][0] and abs(d[k].sum() / 3600 - GOAL["dev"][1]) < 0.0051:
            hits.append(names)
        near.append((abs(n - GOAL["dev"][0]) + 1000 * abs(d[k].sum() / 3600 - GOAL["dev"][1]), n, round(d[k].sum() / 3600, 3), names))
print(len(near), "rules tested;", len(hits), "give both numbers on the development list; closest:")
for x in sorted(near)[:6]:
    print("  ", x)
if hits:
    d, p = table("train")
    for names in sorted(hits, key=len)[:40]:
        k = np.logical_and.reduce([p.get(n, True) for n in names])
        print(int(k.sum()), round(d[k].sum() / 3600, 2), "TRAINING LIST FITS" if int(k.sum()) == GOAL["train"][0] else "", names)
