"""Broken answers of the methods that write text: how many answers the safety rule replaces (evaluate.guard), what share of the errors they cause
without it, how many answers stop at the limit of 256 tokens, and how many of those are kept, i.e. were probably good but too long for the limit.
Usage: broken_answers.py        after evaluate.py; writes results/tables/broken_answers.csv"""
import glob
import json
import os
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from evaluate import RESULTS, TESTS, WORDS, first_errors, scored

HERE = Path(__file__).resolve().parents[1]
HUB = HERE.parent / ".cache/huggingface/hub"
FAMILY = {"gemma-3": "google--gemma-3-12b-it", "gemma-2": "google--gemma-2-9b-it", "gams": "cjvt--GaMS-9B", "gordicaleksa": "gordicaleksa--SlovenianGPT", "sloveniangpt": "gordicaleksa--SlovenianGPT", "eurollm": "utter-project--EuroLLM-9B-Instruct", "llama": "meta-llama--Llama-3.1-8B-Instruct"}
LIMIT = 256
_tokenizers = {}


def tokens(name, texts):
    key = next(v for k, v in FAMILY.items() if k in name.lower())
    if key not in _tokenizers:
        found = glob.glob(f"{HUB}/models--{key}/snapshots/*/tokenizer.json")
        if not found:  # SlovenianGPT has the tokenizer of Mistral 7B
            found = [str(HERE / "models/mistral-7b-v0.1/tokenizer.json")]
        _tokenizers[key] = Tokenizer.from_file(found[0])
    return np.array([len(x.ids) for x in _tokenizers[key].encode_batch(texts, add_special_tokens=False)])


logged = {}  # (model, prompt, N, set): answers cut at the limit; runs with the lists of the word 4-gram fusion (csl-r3-*) are not read here
for log in sorted(glob.glob(str(HERE / "logs/*.log")), key=os.path.getmtime):
    if "csl-r3-" not in log:
        for m in re.finditer(r"^(\S+) (\S+) n=(\d+) (\S+): \d+ prompts, .* s, (\d+) answers cut at 256 tokens", open(log, errors="replace").read().replace("\r", "\n"), re.M):
            logged[m[1].split("/")[-1], m[2], int(m[3]), m[4]] = int(m[5])
jobs = []
for dev in sorted((RESULTS / "prompting").glob("*/*_ARTUR-dev.parquet")):
    kind, n = dev.stem[: -len("_ARTUR-dev")].rsplit("_n", 1)
    files = {c: dev.parent / f"{kind}_n{n}_{c}.parquet" for c in TESTS}
    if not kind.startswith("selection") and all(f.exists() for f in files.values()):
        jobs.append((f"{dev.parent.name}, {kind}, N={n}", kind, int(n), files))
for folder in sorted((RESULTS / "salm_test").glob("*")):
    files = {c: folder / f"{c}.parquet" for c in TESTS}
    if all(f.exists() for f in files.values()):
        jobs.append((folder.name, "speech", 0, files))
rows = []
for name, kind, n, files in jobs:
    done = dict(zip(files, scored([(f, c, kind, n) for c, f in files.items()])))
    row = dict(system=name, answers=0, replaced=0, at_limit=0, at_limit_and_kept=0)
    wrong = total = 0
    raw, rule = [], []
    for c, f in files.items():
        t = pd.read_parquet(f).sort_values("utt")
        finish = (t.finish == "length").to_numpy() if "finish" in t else None  # written since the third round
        t = (t.answer if "answer" in t else t.text).tolist()
        errors, broken = done[c]
        limit = finish if finish is not None else tokens(name, t) >= LIMIT - 2  # the text can be a token or two shorter when it is tokenised again
        for k, v in dict(answers=len(t), replaced=broken.sum(), at_limit=limit.sum(), at_limit_and_kept=(limit & ~broken).sum()).items():
            row[k] += int(v)
        row[f"replaced {c}"] = int(broken.sum())
        wrong, total = wrong + errors[broken].sum(), total + errors.sum()
        raw.append(100 * errors.sum() / WORDS[c].sum())
        rule.append(100 * np.where(broken, first_errors()[c][0], errors).sum() / WORDS[c].sum())
    if finish is None and kind != "speech":  # the exact number stands in the log of vLLM; only which of these answers were kept is estimated
        exact = [logged.get((name.split(", ")[0], kind, n, c)) for c in TESTS]
        assert None not in exact, name
        row["at_limit"] = sum(exact)
    rows.append(row | dict(share_replaced=100 * row["replaced"] / row["answers"], share_of_errors=100 * wrong / total, mean_without_rule=np.mean(raw), mean_with_rule=np.mean(rule)))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/broken_answers.csv", index=False)
print(t[["system", "answers", "replaced", "share_replaced", "share_of_errors", "at_limit", "at_limit_and_kept", "mean_without_rule", "mean_with_rule", *[c for c in t if c.startswith("replaced ")]]].round(2).to_string(index=False))

# recordings of more than 15 s: how many answers of the chosen speech-augmented LLM reached the limit?
from make_lists import MANIFESTS  # noqa: E402

chosen = next(c["label"] for c in pickle.load(open(HERE / "results/tables/chosen.pkl", "rb")) if c["method"] == "SALM")
long = cut = 0
for c in TESTS:
    seconds = np.array([json.loads(line)["duration"] for line in open(MANIFESTS[c], encoding="utf-8")])
    texts = pd.read_parquet(RESULTS / "salm_test" / chosen / f"{c}.parquet").sort_values("utt").text.tolist()
    long, cut = long + int((seconds > 15).sum()), cut + int(((tokens(chosen, texts) >= LIMIT - 2) & (seconds > 15)).sum())
pd.DataFrame([dict(utterances=long, cut=cut)]).to_csv(HERE / "results/tables/long_cut.csv", index=False)
print("recordings of more than 15 s:", long, "| answers at the limit:", cut)
