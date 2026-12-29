"""Number of n-grams and size of the word 4-gram models with all words, from the job logs. Usage: ngram_sizes.py        writes results/tables/ngram_sizes.json"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
out = {}
for log in sorted((HERE / "logs").glob("csl-ngvocab-*.log")) + sorted((HERE / "logs").glob("csl-ngfull-*.log")):
    text = log.read_text(errors="replace")
    for block, name in re.findall(r"(?s)\\data\\\n((?:ngram \d=\d+\n)+).*?models/(words_\w+)\.binary\n", text):
        file = HERE / f"models/{name}.binary"
        if file.exists():
            out[name] = dict(ngrams=[int(x) for x in re.findall(r"=(\d+)", block)], gigabytes=file.stat().st_size / 1e9)
json.dump(out, open(HERE / "results/tables/ngram_sizes.json", "w"), indent=1)
print(out)
