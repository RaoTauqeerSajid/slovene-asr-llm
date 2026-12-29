"""The programs that read the text collection (ngram_text.cpp, overlap.cpp) clean the text themselves, because scoring.clean would be too slow for ten billion words.
This test compares both on Wikipedia articles and on all references: the number of words on both sides, and the words that differ most often.

Usage: check_cleaning.py [<number of articles, default 2000>]"""
import collections
import difflib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate import MANIFESTS
from scoring import clean

HERE = Path(__file__).resolve().parents[1]


def program(texts):
    """Words of the texts after the cleaning of ngram_text.cpp"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "refs.tsv").write_text("none\tqqqq wwww eeee rrrr tttt zzzz\n")
        with open(Path(d) / "texts.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(dict(text=t), ensure_ascii=False) + "\n" for t in texts)
        return subprocess.run([str(HERE / "tools/ngram_text"), str(Path(d) / "refs.tsv"), "1", "1", str(Path(d) / "texts.jsonl")], capture_output=True, text=True, check=True).stdout.split()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    with open(HERE / "work/wikipedia_sl.jsonl", encoding="utf-8") as f:
        articles = [json.loads(next(f))["text"] for _ in range(n)]
    a, b = program(articles), " ".join(clean(t) for t in articles).split()
    print(f"{n} articles: {len(a):,} words with the program, {len(b):,} with scoring.clean ({100 * abs(len(a) - len(b)) / len(b):.3f} % difference)")
    x, y = collections.Counter(a), collections.Counter(b)
    print("  only or more often with the program:", (x - y).most_common(8), "\n  only or more often with scoring.clean:", (y - x).most_common(8))
    for name, file in MANIFESTS.items():
        texts = [clean(json.loads(line)["text"]) for line in open(file, encoding="utf-8")]
        texts = [t for t in texts if t]
        same = program(texts) == " ".join(texts).split()
        print(f"  references of {name}: {'the same words' if same else 'DIFFERENT'}")
