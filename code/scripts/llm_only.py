"""What happens if the LLM alone chooses from the list, without the score of the recogniser? (alpha -> infinity in the rescoring formula)
The second row of each kind adds the length term beta * characters, with beta chosen on ARTUR dev on the grid of tune.py.
Usage: llm_only.py        writes results/tables/llm_only.csv"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS
from tune import BETAS, load_scores, matrices

HERE = Path(__file__).resolve().parents[1]
rows, keep = [], {}
for scorer in ("SlovenianGPT", "GaMS-1B", "GaMS-9B"):
    for n in (5, 10, 100):
        m = {c: matrices(pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "==", c)]), load_scores("plain", scorer, c, mmap_mode="r"), n) for c in ("ARTUR-dev", *TESTS)}

        def errors_with(corpus, beta):
            first, second, chars, errors = m[corpus]
            pick = np.where(np.isfinite(first), second + beta * chars, -np.inf).argmax(1)
            return errors[np.arange(len(pick)), pick]

        fine = float(min(BETAS, key=lambda b: errors_with("ARTUR-dev", b).sum()))
        for beta in (0.0, fine):
            e = {c: errors_with(c, beta) for c in TESTS}
            if (scorer, n, beta) == ("SlovenianGPT", 100, 0.0):
                keep = e
            wer = {c: 100 * e[c].sum() / WORDS[c].sum() for c in TESTS}
            rows.append(dict(scorer=scorer, N=n, beta=beta, **wer, mean=np.mean(list(wer.values()))))
pickle.dump(keep, open(HERE / "results/llm_only_SlovenianGPT.pkl", "wb"))
table = pd.DataFrame(rows)
table.to_csv(HERE / "results/tables/llm_only.csv", index=False)
print(table.round(2).to_string(index=False))
