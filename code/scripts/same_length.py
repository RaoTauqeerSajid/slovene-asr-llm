"""Do the methods still differ when they use the same LLM and the same number of hypotheses?

For every LLM: rescoring, fine-tuned mapping, error correction and hypothesis selection with N = 10 (or N = 5 where only that prompt was run on
the test sets), and the paired difference to rescoring with its 95 % interval.
Usage: same_length.py        after evaluate.py; writes results/tables/same_length.csv"""
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, bootstrap, interval, prompting

HERE = Path(__file__).resolve().parents[1]
LLM = {"gemma-2-27b-it": "Gemma-2-27B", "Llama-3.3-70B-Instruct": "Llama-3.1-70B",  # Llama 3.3 70B is a later instruction-tuned version of Llama 3.1 70B
       "gemma-3-12b-it": "Gemma-3-12B", "gemma-3-27b-it": "Gemma-3-27B", "gemma-2-9b-it": "Gemma-2-9B", "GaMS-9B-Instruct": "GaMS-9B", "GaMS3-12B-Instruct": "GaMS3-12B", "EuroLLM-9B-Instruct": "EuroLLM-9B",
       "Llama-3.1-8B-Instruct": "Llama-3.1-8B", "sloveniangpt-ctc-h2t-128-64": "SlovenianGPT", "sloveniangpt-whisper-ctc-h2t-128-64": "SlovenianGPT",
       "gams-9b-ctc-h2t-128-64": "GaMS-9B", "gams-9b-whisper-ctc-h2t": "GaMS-9B"}


def mean(e):
    return float(np.mean([100 * e[c].sum() / WORDS[c].sum() for c in TESTS]))


if __name__ == "__main__":
    everything = list(prompting())
    runs = [c for c in everything if set(c["errors"]) == set(TESTS)]
    # one configuration per LLM and kind: the one with the lowest development WER among those with test runs
    best = {}
    for c in runs:
        folder, n = c["label"].split(",")[0], int(re.search(r"N=(\d+)", c["label"])[1])
        key = (LLM[folder], c["method"], folder if c["method"] == "H2T mapping" else "")
        if c["method"] == "H2T mapping" and n != 10:
            continue
        if key not in best or c["dev_wer"] < best[key][0]["dev_wer"]:
            best[key] = (c, n)
    for (llm, method, _), (c, _) in best.items():  # the choice must not depend on which prompts were run on the test sets
        better = [x["label"] for x in everything if x["method"] == method != "H2T mapping" and LLM[x["label"].split(",")[0]] == llm and x["dev_wer"] < c["dev_wer"]]
        if better:
            print(f"NOTE: {llm}, {method}: better on the development set than {c['label']}, but without a test run: {better}")
    rows, systems = [], []
    for (llm, method, folder), (c, n) in best.items():
        r = pickle.load(open(HERE / f"results/rescoring/plain__{llm}.pkl", "rb"))[n]
        systems += [dict(errors=c["errors"]), dict(errors={k: r["errors"][k] for k in TESTS})]
        by_set = {k: 100 * (int(c["errors"][k].sum()) - int(r["errors"][k].sum())) / WORDS[k].sum() for k in TESTS}  # difference to rescoring on every test set
        rows.append(dict(llm=llm, method=method, configuration=c["label"], N=n, dev=c["dev_wer"], mean=mean(c["errors"]), rescoring=mean(r["errors"]), rescoring_dev=r["dev_wer"], **by_set))
    draws = bootstrap(systems)
    for i, r in enumerate(rows):
        r["difference"] = r["mean"] - r["rescoring"]
        r["low"], r["high"] = interval(draws[2 * i] - draws[2 * i + 1])
    table = pd.DataFrame(rows).sort_values(["llm", "method", "configuration"])
    table.to_csv(HERE / "results/tables/same_length.csv", index=False)
    print(table.round(2).to_string(index=False))
