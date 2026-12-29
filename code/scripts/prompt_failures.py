"""How often does a prompted LLM ignore the format? Share of answers to the correction prompt that are at least twice as long as the longest hypothesis
(a repeated list, the example or an explanation), and share of answers that repeat the example of the prompt.
Usage: prompt_failures.py        writes results/tables/prompt_failures.csv"""
import pickle
from pathlib import Path

import pandas as pd

from evaluate import TESTS, refs
from scoring import clean_prompted, word_errors

HERE = Path(__file__).resolve().parents[1]
ten = pickle.load(open(HERE / "work/ten_best.pkl", "rb"))
rows = []
for folder, kind, n in (("Llama-3.1-8B-Instruct", "one-shot-gec", 5), ("EuroLLM-9B-Instruct", "zero-shot-gec", 5), ("GaMS-9B-Instruct", "one-shot-gec", 10), ("gemma-2-9b-it", "one-shot-gec", 10),
                        ("gemma-3-12b-it", "task-activating-gec", 10), ("gemma-3-27b-it", "one-shot-gec", 10)):
    long = example = count = wrong = total = 0
    for c in TESTS:
        a = [clean_prompted(x) for x in pd.read_parquet(HERE / f"results/prompting/{folder}/{kind}_n{n}_{c}.parquet").sort_values("utt").answer]
        for u, (x, h) in enumerate(zip(a, ten[c], strict=True)):
            bad = len(x.split()) >= 2 * max(1, max(len(t.split()) for t in h[:n]))
            e = word_errors(refs(c)[u], x)
            long, count, total, wrong = long + bad, count + 1, total + e, wrong + e * bad
            example += "razmere pa mi niso dale dihati" in x
    rows.append(dict(llm=folder, prompt=kind, N=n, answers=count, too_long=100 * long / count, share_of_errors=100 * wrong / total, example_repeated=100 * example / count))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/prompt_failures.csv", index=False)
print(t.round(2).to_string(index=False))
