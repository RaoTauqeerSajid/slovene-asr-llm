"""Would the choice of the model on the development set be different without the sentences that occur in the searched texts? Development WER on the sentences of at least five words
that were not found: of the 16 LLMs (plain lists, N = 100) with the weights of the paper and with weights chosen on these sentences, and of the four mapping models (ten hypotheses).
Usage: dev_choice.py        after overlap_groups.py and evaluate.py; writes results/tables/dev_choice.csv"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compare import ADAPTED, GENERAL
from evaluate import TESTS, WORDS, prompting
from tune import load_scores, matrices, search

HERE, DEV = Path(__file__).resolve().parents[1], "ARTUR-dev"
clean = np.array(pickle.load(open(HERE / "results/overlap/groups.pkl", "rb"))["any"][DEV]) == "clean"
words = WORDS[DEV]
part = lambda e: (100 * e.sum() / words.sum(), 100 * e[clean].sum() / words[clean].sum())  # noqa: E731


def llm(s):
    frame = pd.read_parquet(HERE / "lists/plain_clean.parquet", filters=[("set", "==", DEV)])
    m = tuple(x[clean] for x in matrices(frame, load_scores("plain", s, DEV, mmap_mode="r"), 100))
    total, alpha, beta = search(m)
    r = pickle.load(open(HERE / f"results/rescoring/plain__{s}.pkl", "rb"))[100]
    dev, own = part(r["errors"][DEV])
    return dict(use="rescoring", model=s, dev=dev, not_found=own, not_found_own_weights=100 * total / words[clean].sum(), alpha=alpha, beta=beta, mean=r["mean_wer"])


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(llm, (*ADAPTED, *GENERAL)))
    for lists in ("plain", "words"):
        for c in prompting(*([] if lists == "plain" else [lists])):
            if c["method"] == "H2T mapping" and c["label"].endswith("N=10"):
                dev, own = part(np.asarray(c["dev_errors"]))
                rows.append(dict(use=f"mapping, {lists}", model=c["label"].split(",")[0], dev=dev, not_found=own, mean=np.mean([100 * c["errors"][x].sum() / WORDS[x].sum() for x in TESTS])))
    t = pd.DataFrame(rows)
    t["utterances"], t["words"] = clean.sum(), words[clean].sum()
    t.to_csv(HERE / "results/tables/dev_choice.csv", index=False)
    print(t.round(3).to_string(index=False))
