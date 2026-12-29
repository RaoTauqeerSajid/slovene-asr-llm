"""Step 1: re-score every archived output of the thesis under the protocol in scoring.py. Reads exp/ and beams/ only.

Usage: rescore_archive.py <family>[,<family>...]     (families are the folder names under exp/, plus ASR and KenLM)
Writes results/archive_errors_<first family>.pkl: {(run, beam): {corpus: per-utterance error array}}
For the speech-augmented LLM (speechlm, on its own): {(run, beam): {corpus: {errors, raw, replaced}}} with and without the safety rule of evaluate.guard
"""
import csv
import glob
import json
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from scoring import CORPORA, clean, clean_prompted, map_selection, word_errors  # noqa: E402

csv.field_size_limit(10**9)
HOME = Path(__file__).resolve().parents[2]
DATA = HOME.parent / "datasets"
OUT = HOME / "csl-paper" / "results"
PROMPTED = {"zero-shot-gec", "one-shot-gec", "task-activating-gec", "h2t-mapping", "speechlm"}
FIRST_PASS = {
    "ASR": "exp/beam-search/2025-08-29___23-28-44_633/beams",
    "KenLM": "exp/beam-search-4-gram/2025-08-29___23-28-42_808/beams",
}


def references(path):
    return [json.loads(line)["text"] for line in open(DATA / f"{path}.nemo", encoding="utf-8")]


def read_lists(path, beam):
    rows = [line.rstrip("\n").rsplit("\t", 1)[0] for line in open(path, encoding="utf-8", errors="replace")]
    return [rows[i : i + beam] for i in range(0, len(rows), beam)]


def job(task):
    key, corpus, path, file = task
    family, beam = key[0].split("/")[0], key[1]
    refs = [clean(t) for t in references(path)]
    if family in FIRST_PASS:
        outputs = [clean(h[0]) for h in read_lists(file, int(beam))]
    else:
        with open(file, encoding="utf-8", newline="") as f:
            raw = [r["asr+llm_best_hypothesis"] or "" for r in csv.DictReader(f, delimiter="\t")]
        if family == "zero-shot-selection":
            lists = read_lists(HOME / f"beams/original/{path}/preds_out_width{beam}_alpha1.0_beta0.0.tsv", int(beam))
            outputs = [map_selection(a, [clean(h) for h in hyps]) for a, hyps in zip(raw, lists)]
        elif family in PROMPTED:
            outputs = [clean_prompted(a) for a in raw]
        else:
            outputs = [clean(a) for a in raw]
    assert len(outputs) == len(refs), (key, corpus, len(outputs), len(refs))
    if family == "speechlm":
        from evaluate import guard

        texts, broken = guard(corpus, outputs)
        a, b = (np.array([word_errors(r, h) for r, h in zip(refs, o)], dtype=np.int32) for o in (texts, outputs))
        return key, corpus, dict(errors=a, raw=b, replaced=int(broken.sum()))
    return key, corpus, np.array([word_errors(r, h) for r, h in zip(refs, outputs)], dtype=np.int32)


def tasks(families):
    for family in families:
        if family in FIRST_PASS:
            for beam in (5, 10, 50, 100):
                for corpus, path in CORPORA:
                    file = HOME / FIRST_PASS[family] / path / f"preds_out_width{beam}_alpha1.0_beta0.0.tsv"
                    yield (family, str(beam)), corpus, path, str(file)
            continue
        parts = {}
        for run in sorted(glob.glob(f"{HOME}/exp/{family}/*/20*/results")):
            found = {}
            for corpus, path in CORPORA:
                for file in glob.glob(f"{run}/{path}/*.tsv"):
                    m = re.search(r"_(5|10|50|100)\.tsv$", file)
                    found.setdefault(m.group(1) if m else "-", []).append((corpus, path, file))
            name = run.replace(f"{HOME}/exp/", "").replace("/results", "")
            if family == "speechlm" and len(found.get("-", [])) < len(CORPORA):  # one variant was run on four and on two test sets separately
                parts.setdefault(name.rsplit("/", 1)[0], []).append((name, found.get("-", [])))
            for beam, files in found.items():
                if len(files) == len(CORPORA):  # skip runs that never finished all six test sets
                    for corpus, path, file in files:
                        yield (name, beam), corpus, path, file
        for runs in parts.values():
            files = [x for _, found in runs for x in found]
            if len(files) == len(CORPORA) == len({x[0] for x in files}):
                for corpus, path, file in files:
                    yield (runs[0][0], "-"), corpus, path, file


if __name__ == "__main__":
    families = sys.argv[1].split(",")
    result = {}
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 12) as pool:
        for key, corpus, errors in pool.map(job, list(tasks(families))):
            result.setdefault(key, {})[corpus] = errors
    pickle.dump(result, open(OUT / f"archive_errors_{families[0]}.pkl", "wb"))
    if not (OUT / "reference_words.pkl").exists():
        words = {c: np.array([len(clean(t).split()) for t in references(p)], dtype=np.int32) for c, p in CORPORA}
        pickle.dump(words, open(OUT / "reference_words.pkl", "wb"))
    print(families, len(result), "configurations")
