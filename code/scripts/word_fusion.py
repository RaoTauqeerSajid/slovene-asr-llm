"""Beam search with a word 4-gram model (tools/word_beam): choose alpha and beta on ARTUR dev, then write the lists of all sets. Standard library only.

The weights are searched with the beam width of the experiments (100), first in steps of 0.1 and 0.2, then in steps of 0.02 and 0.04 around the best
point. If the best point lies on the border of the coarse grid, the grid is extended. The WER is that of the first hypothesis after equal texts have
been merged, as in make_lists.py. Words outside the vocabulary of the model get a penalty (ngram_score.UNKNOWN; see word_beam.cpp), which is not
tuned; --no-penalty leaves it out.
--weights=<alpha>:<beta> takes these weights instead of a search for the best ones.
Usage: word_fusion.py <model.binary> <name of the lists> <threads> [--no-lists] [--no-penalty] [--weights=<alpha>:<beta>]
       writes results/fusion/<name>.csv (all weights with their WER), results/fusion/<name>.json (the choice) and lists/<name>/<set>_width100.tsv"""
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
MODEL, NAME, THREADS = sys.argv[1:4]
PENALTY = 0 if "--no-penalty" in sys.argv else round(10 * math.log(10), 6)  # as in ngram_score.py
SETS = ("ARTUR-dev", "ARTUR", "CV", "FLEURS", "GVL", "Sofes", "VoxPopuli")
out = HERE / "results/fusion"
out.mkdir(exist_ok=True)
known = {}
if (out / f"{NAME}.csv").exists():
    known = {(float(r["alpha"]), float(r["beta"])): float(r["dev_wer"]) for r in csv.DictReader(open(out / f"{NAME}.csv"))}


def search(corpus, weights, target):
    command = [str(HERE / "tools/word_beam"), str(HERE / "work/pieces.txt"), str(HERE / f"logprobs/{corpus}.npy"), str(HERE / f"logprobs/{corpus}.offsets.npy"), MODEL, "100", THREADS,
               ",".join(f"{a:.3f}:{b:.3f}" for a, b in weights), target, f"unk={PENALTY}"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        print(line.rstrip(), flush=True)
        yield line
    assert process.wait() == 0


def evaluate(points):
    todo = [p for p in points if p not in known]
    if todo:
        for line in search("ARTUR-dev", todo, f"refs:{HERE / 'work/refs.tsv'}:ARTUR-dev"):
            found = re.match(r"alpha (\S+) beta (\S+) errors \d+ wer (\S+)", line)
            if not found:
                continue
            a, b, w = found.groups()
            known[round(float(a), 3), round(float(b), 3)] = float(w)
            with open(out / f"{NAME}.csv", "w") as f:
                f.write("alpha,beta,dev_wer\n" + "".join(f"{x},{y},{z}\n" for (x, y), z in sorted(known.items(), key=lambda k: k[1])))
    return min(points, key=lambda p: (known[p], p))


step = lambda lo, hi, d: [round(lo + i * d, 3) for i in range(round((hi - lo) / d) + 1)]  # noqa: E731
a_lo, a_hi, b_lo, b_hi = 0.3, 1.0, -0.2, 0.8
fixed = [tuple(map(float, x[10:].split(":"))) for x in sys.argv if x.startswith("--weights=")]
if fixed:
    best = evaluate(fixed)
while not fixed:
    best = evaluate([(a, b) for a in step(a_lo, a_hi, 0.1) for b in step(b_lo, b_hi, 0.2)])
    print("coarse grid:", best, known[best], flush=True)
    if best[0] == a_lo and a_lo > 0:
        a_lo = round(max(0, a_lo - 0.2), 3)
    elif best[0] == a_hi:
        a_hi = round(a_hi + 0.2, 3)
    elif best[1] == b_lo:
        b_lo = round(b_lo - 0.4, 3)
    elif best[1] == b_hi:
        b_hi = round(b_hi + 0.4, 3)
    else:
        break
for da, db in () if fixed else ((0.04, 0.08), (0.02, 0.04)):
    best = evaluate(sorted({best, *((round(best[0] + i * da, 3), round(best[1] + j * db, 3)) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2) if best[0] + i * da >= 0)}))
json.dump(dict(model=MODEL, penalty=PENALTY, alpha=best[0], beta=best[1], dev_wer=known[best], points=len(known)), open(out / f"{NAME}.json", "w"))
print("chosen:", best, "dev WER", known[best], len(known), "points", flush=True)
if "--no-lists" not in sys.argv:
    (HERE / "lists" / NAME).mkdir(exist_ok=True)
    for c in SETS:
        list(search(c, [best], str(HERE / f"lists/{NAME}/{c}_width100.tsv")))
