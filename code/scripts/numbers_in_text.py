"""How do the corpora and the text collection write numbers? The references that spell numbers out cannot be found in text with digits, and a language
model trained on such text knows spelled numbers less well.
For every set: references with digits, and references of 5 or more words with a number of eleven or more in words.
For the text: share of the words that contain a digit, and of number words, in a sample of the filtered text collection.
Usage: numbers_in_text.py        writes results/tables/numbers_in_text.csv"""
import json
import re
import subprocess
from pathlib import Path

import pandas as pd

from evaluate import refs
from make_lists import MANIFESTS

HERE = Path(__file__).resolve().parents[1]
ONES = "en|ena|eno|dva|dve|tri|štiri|pet|šest|sedem|osem|devet"
TENS = "dvajset|trideset|štirideset|petdeset|šestdeset|sedemdeset|osemdeset|devetdeset"
NUMBER = re.compile(rf"^(?:enajst|dvanajst|trinajst|štirinajst|petnajst|šestnajst|sedemnajst|osemnajst|devetnajst)(?:ih|im|imi|i|a|o|e|ega|em|emu)?$|^(?:(?:{ONES})in)?(?:{TENS})(?:ih|im|imi|i|a|o|e|ega|em|emu)?$|^(?:dve|tri|štiri|pet|šest|sedem|osem|devet)?sto(?:tih|tim|timi|ti|ta|to|tega)?$|^tisoč\w{{0,3}}$|^milijon\w{{0,3}}$|^milijard\w{{0,3}}$")
rows = []
for c in MANIFESTS:
    raw = [json.loads(line)["text"] for line in open(MANIFESTS[c], encoding="utf-8")]
    texts = refs(c)
    long = [t for t in texts if len(t.split()) >= 5]
    words = [w for t in texts for w in t.split()]
    rows.append(dict(text=c, references=len(texts), with_digits=100 * sum(any(x.isdigit() for x in t) for t in raw) / len(raw), long=len(long), long_with_number_word=100 * sum(any(NUMBER.match(w) for w in t.split()) for t in long) / len(long),
                     words=len(words), number_words=100 * sum(bool(NUMBER.match(w)) for w in words) / len(words)))
C = "$TEXT_COLLECTION"
for name, file in (("metaFida", f"{C}/slovene_corpora/metafida_exact_dedup.jsonl"), ("MaCoCu", f"{C}/slovene_corpora/macocu_sl_fdedup.jsonl"), ("CLASSLA-web", f"{C}/slovene_corpora/CLASSLA-web-2024_sl_fdedup.jsonl"), ("Wikipedia", str(HERE / "work/wikipedia_sl.jsonl"))):
    size = Path(file).stat().st_size
    digit = spelled = total = 0
    for k in range(20):  # 20 places in the file, 1 MB each
        with open(file, "rb") as f:
            f.seek(size * k // 20)
            f.readline()
            for line in f.read(1_000_000).split(b"\n")[:-1]:
                try:
                    text = json.loads(line)["text"]
                except (ValueError, KeyError):
                    continue
                for w in re.findall(r"\w+", text.lower()):
                    total += 1
                    digit += any(x.isdigit() for x in w)
                    spelled += bool(NUMBER.match(w))
    rows.append(dict(text=name, words=total, words_with_digits=100 * digit / max(1, total), number_words=100 * spelled / max(1, total)))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/numbers_in_text.csv", index=False)
print(t.round(2).to_string(index=False))
