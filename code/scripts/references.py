"""The references of the test sets and the development set after the normalisation of the scoring, one per line: the list that the search in the text collection, the filter of the 4-gram model
(ngram_text.cpp) and the search with this model (word_fusion.py) read.
Usage: references.py [--check]        writes work/refs.tsv (<set>:<number of the utterance><TAB><text>); --check compares it with the file in use and writes nothing"""
import json
import sys
from pathlib import Path

from make_lists import MANIFESTS
from scoring import clean

FILE = Path(__file__).resolve().parents[1] / "work/refs.tsv"

if __name__ == "__main__":
    lines = {f"{c}:{i}\t{clean(json.loads(line)['text'])}" for c, file in MANIFESTS.items() for i, line in enumerate(open(file, encoding="utf-8"))}
    if "--check" in sys.argv:
        old = set(FILE.read_text(encoding="utf-8").splitlines())
        print(len(lines), "references;", len(old), "in the file; different:", len(lines ^ old), sorted(lines ^ old)[:6])
    else:
        order = {c: k for k, c in enumerate(MANIFESTS)}
        key = lambda x: (order[x.split(":")[0]], int(x.split("\t")[0].split(":")[1]))  # noqa: E731
        FILE.write_text("\n".join(sorted(lines, key=key)) + "\n", encoding="utf-8")
