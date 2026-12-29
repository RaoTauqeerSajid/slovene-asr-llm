"""Of the two early speech models, the one with the lower WER on the ARTUR development set, with the rule for broken answers (evaluate.guard)."""
import json
import pickle

import pandas as pd

from scoring import clean, clean_prompted, word_errors

DEV = "/home_ro/manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo"
MODELS = ("conformer-ctc-sloveniangpt", "conformer-ctc-gams-9b")


def early_winner(folder="/paper/results/salm_dev", manifest=DEV, lists="/paper/work/ten_best.pkl"):
    references = [clean(json.loads(line)["text"]) for line in open(manifest, encoding="utf-8")]
    ten = pickle.load(open(lists, "rb"))["ARTUR-dev"]
    wer = {}
    for m in MODELS:
        answers = [clean_prompted(t) for t in pd.read_parquet(f"{folder}/{m}.parquet").sort_values("utt").text]
        broken = [len(a.split()) >= 2 * max(1, *(len(h.split()) for h in x)) for a, x in zip(answers, ten, strict=True)]
        errors = sum(word_errors(r, x[0] if b else a) for r, a, x, b in zip(references, answers, ten, broken, strict=True))
        wer[m] = 100 * errors / sum(len(r.split()) for r in references)
    print("development WER of the early models:", {k: round(v, 3) for k, v in wer.items()}, flush=True)
    return min(wer, key=wer.get)
