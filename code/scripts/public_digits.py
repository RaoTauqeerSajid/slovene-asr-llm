"""Digits in the output of the public recognisers: WER (%) on the first 2,000 utterances of the development set with the unchanged output, with the digits turned into Slovene
words (numbers_sl.py, the way of the paper), and with all tokens that contain digits disabled in decoding.
Usage: public_digits.py        writes results/tables/public_digits.csv"""
import json
from pathlib import Path

import pandas as pd

from make_lists import MANIFESTS
from numbers_sl import spell_numbers
from scoring import clean, word_errors

HERE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    refs = [clean(json.loads(line)["text"]) for line in open(MANIFESTS["ARTUR-dev"], encoding="utf-8")]
    rows = []
    for m in ("whisper-large-v3", "canary-1b-v2", "parakeet-tdt-0.6b-v3"):
        row = dict(recogniser=m)
        for name, tail, change in (("unchanged", "", str), ("converted", "", spell_numbers), ("disabled", "_spell", str)):
            d = pd.read_parquet(HERE / f"results/asr/{m}{tail}_first2000/ARTUR-dev.parquet")
            row[name] = 100 * sum(word_errors(refs[u], clean(change(t))) for u, t in zip(d.utt, d.text)) / sum(len(refs[u].split()) for u in d.utt)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/public_digits.csv", index=False)
    print(t.round(2).to_string(index=False))
