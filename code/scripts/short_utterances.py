"""Do the probabilities of the hypotheses help above all on short utterances? Development WER on utterances of fewer than five words and on the others: for the
recogniser, rescoring, mapping, and for every prompted LLM with its best prompt that contains the probabilities and the same prompt without them.

Usage: short_utterances.py        after evaluate.py; writes results/tables/short_utterances.csv"""
from pathlib import Path

import pandas as pd

from evaluate import WORDS, everything, first_errors

HERE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    configs = {c["label"]: c for c in everything() if "dev_errors" in c and not c["method"].startswith("ASR + ")}
    short = WORDS["ARTUR-dev"] < 5
    rows = []

    def add(system, kind, label):
        e = configs[label]["dev_errors"] if label in configs else first_errors()["ARTUR-dev"][0]
        rows.append(dict(system=system, kind=kind, configuration=label, **{k: 100 * e[m].sum() / WORDS["ARTUR-dev"][m].sum() for k, m in (("short", short), ("long", ~short), ("all", short | ~short))}))

    add("recogniser", "", "Conformer-CTC, beam 100")
    add("SlovenianGPT", "rescoring", "SlovenianGPT, N=10")
    add("mapping", "", min((c for c in configs.values() if c["method"] == "H2T mapping"), key=lambda c: c["dev_wer"])["label"])
    for method in ("GEC prompting", "Hypothesis selection"):
        for folder in dict.fromkeys(k.split(",")[0] for k, c in configs.items() if c["method"] == method):
            with_scores = [c for k, c in configs.items() if c["method"] == method and k.startswith(folder + ",") and "scores" in k]
            if not with_scores:
                continue
            label = min(with_scores, key=lambda c: c["dev_wer"])["label"]
            same = label.replace("+scores", "")
            same = same if same in configs else same.replace(", selection,", ",")  # the original prompt has no name of its own
            add(folder, f"{method}, with", label)
            add(folder, f"{method}, without", same)
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "results/tables/short_utterances.csv", index=False)
    print(int(short.sum()), "short utterances with", int(WORDS["ARTUR-dev"][short].sum()), "words;", int((~short).sum()), "others with", int(WORDS["ARTUR-dev"][~short].sum()))
    print(t.round(2).to_string(index=False))
