"""The rule for broken answers (evaluate.guard) with other factors, and digits in the answers of LLMs.

rule_factors.csv: mean WER of the methods that write text without the rule and with a factor of 1.5, 2 (the rule of the paper) and 3, and the number of
replaced answers. digits.csv: test answers that contain a digit, and the mean WER if these answers did not count as wrong at the digits (the words with
digits are taken out of the answer and as many wrong words are forgiven).
Usage: rule_checks.py        after evaluate.py"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, errors_of, first_errors, guard, ten_best
from scoring import clean_prompted

HERE = Path(__file__).resolve().parents[1]
P = HERE / "results/prompting"

if __name__ == "__main__":
    chosen = {c["method"]: c["label"] for c in pickle.load(open(HERE / "results/tables/chosen.pkl", "rb"))}
    model, prompt, _ = chosen["GEC prompting"].split(", ")
    systems = {f"{model}, {prompt}": P / f"{model}/{prompt}_n10_%s.parquet", "gemma-3-27b-it, one-shot-gec+scores": P / "gemma-3-27b-it/one-shot-gec+scores_n10_%s.parquet", "EuroLLM-9B-Instruct, one-shot-gec": P / "EuroLLM-9B-Instruct/one-shot-gec_n10_%s.parquet",
               "GaMS-9B-Instruct, task-activating-gec+scores": P / "GaMS-9B-Instruct/task-activating-gec+scores_n10_%s.parquet",
               **{m: P / f"{m}/h2t_n10_%s.parquet" for m in ("sloveniangpt-ctc-h2t-128-64", "sloveniangpt-whisper-ctc-h2t-128-64", "gams-9b-ctc-h2t-128-64", "gams-9b-whisper-ctc-h2t")}, f"speech, {chosen['SALM']}": HERE / f"results/salm_test/{chosen['SALM']}/%s.parquet"}
    longest = {c: np.array([max(1, *(len(h.split()) for h in x)) for x in ten_best()[c]]) for c in TESTS}
    first = first_errors()
    factors, digits = [], []
    for name, file in systems.items():
        if not Path(str(file) % "VoxPopuli").exists():
            print("NOTE: no test run of", name)
            continue
        frames = {c: pd.read_parquet(str(file) % c).sort_values("utt") for c in TESTS}
        out = {c: [clean_prompted(x) for x in (f.answer if "answer" in f else f.text)] for c, f in frames.items()}
        e, n = {c: errors_of(c, out[c]) for c in TESTS}, {c: np.array([len(x.split()) for x in out[c]]) for c in TESTS}
        mean = lambda err: float(np.mean([100 * err[c].sum() / WORDS[c].sum() for c in TESTS]))  # noqa: E731
        row = dict(system=name, without=mean(e))
        for factor in (1.5, 2, 3):
            broken = {c: n[c] >= factor * longest[c] for c in TESTS}
            row |= {f"wer {factor}": mean({c: np.where(broken[c], first[c][0], e[c]) for c in TESTS}), f"replaced {factor}": sum(int(b.sum()) for b in broken.values())}
        factors.append(row)
        kept = {c: guard(c, out[c])[0] for c in TESTS}
        has = {c: np.array([sum(any(ch.isdigit() for ch in w) for w in x.split()) for x in kept[c]]) for c in TESTS}
        final = {c: errors_of(c, kept[c]) for c in TESTS}
        digits.append(dict(system=name, answers=sum(int((h > 0).sum()) for h in has.values()), words=sum(int(h.sum()) for h in has.values()), wer=mean(final), wer_forgiven=mean({c: np.maximum(0, final[c] - has[c]) for c in TESTS})))
    for name, rows in (("rule_factors", factors), ("digits", digits)):
        t = pd.DataFrame(rows)
        t.to_csv(HERE / f"results/tables/{name}.csv", index=False)
        print(t.round(3).to_string(index=False), "\n")
