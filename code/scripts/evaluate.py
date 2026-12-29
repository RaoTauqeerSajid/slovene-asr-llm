"""Collect every method, pick one configuration per method on ARTUR dev, and test the differences.

Each configuration is a dict with: method, label, dev_wer (None if there is no dev run) and errors per test utterance.
Methods that write text (error correction, mapping, speech-augmented LLM) have a safety rule, see guard(); their configurations are chosen with
the rule, and errors_raw and dev_raw hold the results without it.
Differences are tested with a paired cluster bootstrap. Utterances of one speaker, lecture, sentence or speech are not
independent, so whole groups are resampled. The mean WER is the plain average over the six test sets, as in the thesis.

Usage: evaluate.py            prints the tables and writes results/tables/*.csv
"""
import hashlib
import json
import pickle
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from make_lists import MANIFESTS
from scoring import CORPORA, artur_speaker, clean, clean_prompted, map_selection, word_errors

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
TESTS = [c for c, _ in CORPORA]
WORDS = pickle.load(open(RESULTS / "reference_words_all.pkl", "rb"))
_refs, _ten, _first = {}, {}, {}
DRAWS, BLOCK = 100_000, 2_000


def refs(corpus):
    if corpus not in _refs:
        _refs[corpus] = [clean(json.loads(line)["text"]) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    return _refs[corpus]


def wer(errors, corpus):
    return 100 * errors.sum() / WORDS[corpus].sum()


def errors_of(corpus, outputs):
    return np.array([word_errors(r, o) for r, o in zip(refs(corpus), outputs, strict=True)], dtype=np.int32)


def first_pass(name, method, label):
    frame = pd.read_parquet(HERE / f"lists/{name}_clean.parquet", columns=["set", "utt", "rank", "errors"])
    frame = frame[frame["rank"] == 0]
    errors = {c: g.sort_values("utt").errors.to_numpy() for c, g in frame.groupby("set")}
    return dict(method=method, label=label, dev_wer=wer(errors.pop("ARTUR-dev"), "ARTUR-dev"), errors=errors)


def greedy():
    frame = pd.read_parquet(HERE / "lists/greedy.parquet", columns=["set", "utt", "errors"])
    errors = {c: g.sort_values("utt").errors.to_numpy() for c, g in frame.groupby("set")}
    return dict(method="ASR greedy", label="Conformer-CTC, greedy", dev_wer=wer(errors.pop("ARTUR-dev"), "ARTUR-dev"), errors=errors)


def greedy_texts():
    frame = pd.read_parquet(HERE / "lists/greedy.parquet", columns=["set", "utt", "text"])
    return {c: g.sort_values("utt").text.tolist() for c, g in frame.groupby("set") if c in TESTS}


def rescoring(name, method):
    for file in sorted((RESULTS / "rescoring").glob(f"{name}__*.pkl")):
        scorer = file.stem.split("__")[1]
        if method and scorer == "SloBERTa":  # the combination in the main table is the 4-gram with a causal LLM
            continue
        for n, r in pickle.load(open(file, "rb")).items():
            kind = "Masked rescoring" if scorer == "SloBERTa" else "N-gram rescoring" if scorer.startswith("Words-") else "Causal rescoring"
            errors = {c: r["errors"][c] for c in TESTS}
            yield dict(method=method or kind, label=f"{scorer}, N={n}", dev_wer=r["dev_wer"], errors=errors, dev_errors=r["errors"]["ARTUR-dev"])


def combined():
    """LLM and word n-gram model together (combine.py), three weights from ARTUR dev; the files words__* use the lists of the search with this model."""
    for file in sorted((RESULTS / "rescoring_combined").glob("*+Words-all.pkl")):
        r = pickle.load(open(file, "rb"))
        lists, _, pair = file.stem.rpartition("__")
        if not pair.startswith("SloBERTa"):
            yield dict(method="ASR + word 4-gram + causal rescoring" if lists == "words" else "N-gram and causal rescoring", label=f"{pair}, N=100", dev_wer=r["dev_wer"], errors={c: r["errors"][c] for c in TESTS}, dev_errors=r["errors"]["ARTUR-dev"])


def ten_best(name="plain"):
    """{set: ten best hypotheses of every utterance}, kept in a small file so that the millions of texts are read only once. name: plain, or words
    for the lists of the word 4-gram fusion."""
    if name in _ten:
        return _ten[name]
    file = HERE / ("work/ten_best.pkl" if name == "plain" else f"work/ten_best_{name}.pkl")
    if not file.exists():
        lists = pd.read_parquet(HERE / f"lists/{name}_clean.parquet", columns=["set", "utt", "rank", "text_id"], filters=[("rank", "<", 10)])
        lists = lists.sort_values(["set", "utt", "rank"])
        texts = pq.read_table(HERE / "work/texts.parquet", columns=["text"])["text"].take(lists.text_id.to_numpy()).to_pylist()
        lists = lists.assign(t=texts)
        pickle.dump({c: g.groupby("utt").t.agg(list).tolist() for c, g in lists.groupby("set")}, open(file, "wb"))
    _ten[name] = pickle.load(open(file, "rb"))
    return _ten[name]


def guard(corpus, outputs, name="plain"):
    """Safety rule for generated text: an answer with at least twice as many words as the longest of the ten best hypotheses is broken (a repeated
    list, the example of the prompt, an explanation, an endless loop) and is replaced by the first hypothesis. An empty hypothesis counts as one word.
    Returns the texts and a mask of the replaced ones."""
    lists = ten_best(name)[corpus]
    broken = np.array([len(o.split()) >= 2 * max(1, *(len(h.split()) for h in x)) for o, x in zip(outputs, lists, strict=True)])
    return [x[0] if b else o for o, x, b in zip(outputs, lists, broken)], broken


def score_file(job):
    """Errors of one file of answers without the safety rule, and a mask of the answers that the rule replaces (None for hypothesis selection,
    whose output is always one of the hypotheses)."""
    file, corpus, kind, n, *name = job  # name of the lists, if they are not the plain ones
    frame = pd.read_parquet(file).sort_values("utt")
    answers = (frame.answer if "answer" in frame else frame.text).tolist()
    if kind == "selection":
        return errors_of(corpus, [map_selection(a, x[:n]) for a, x in zip(answers, ten_best(*name)[corpus], strict=True)]), None
    outputs = [clean_prompted(a) for a in answers]
    return errors_of(corpus, outputs), guard(corpus, outputs, *name)[1]


def scored(jobs):
    """score_file for many files, four at a time. The results are kept in work/generated.pkl until a file or the rules in scoring.py change."""
    rules = hashlib.sha256((HERE / "scripts/scoring.py").read_bytes()).hexdigest()
    store, key = HERE / "work/generated.pkl", lambda j: (str(j[0].relative_to(HERE)), j[0].stat().st_mtime_ns, *j[2:], rules)
    known = pickle.load(open(store, "rb")) if store.exists() else {}
    missing = [j for j in jobs if key(j) not in known]
    if missing:
        for c in {j[1] for j in missing}:  # read once, before the workers start
            refs(c), [ten_best(*j[4:]) for j in missing]
        with ProcessPoolExecutor(4) as pool:
            known.update(zip(map(key, missing), pool.map(score_file, missing)))
        pickle.dump({k: v for k, v in known.items() if k[-1] == rules}, open(store, "wb"))
    return [known[key(j)] for j in jobs]


def configuration(method, label, results, name="plain", **more):
    """One method that writes text. results: {corpus: (errors, replaced)}"""
    first = {c: e[0] for c, e in first_errors(name).items()}
    raw = {c: e for c, (e, _) in results.items()}
    errors = {c: e if b is None else np.where(b, first[c], e) for c, (e, b) in results.items()}
    dev_errors = errors["ARTUR-dev"]
    dev, dev_raw = (wer(x.pop("ARTUR-dev"), "ARTUR-dev") for x in (errors, raw))
    return dict(method=method, label=label, dev_wer=dev, errors=errors, dev_raw=dev_raw, dev_errors=dev_errors, errors_raw=raw, replaced={c: int(b.sum()) for c, (_, b) in results.items() if b is not None}, **more)


def first_errors(name="plain"):
    """{corpus: (errors of the first hypothesis,)} of a family of lists, development set included."""
    if name not in _first:
        frame = pd.read_parquet(HERE / f"lists/{name}_clean.parquet", columns=["set", "utt", "rank", "errors"], filters=[("rank", "==", 0)])
        _first[name] = {c: (g.sort_values("utt").errors.to_numpy(),) for c, g in frame.groupby("set")}
    return _first[name]


def prompting(name="plain"):
    """All prompted and fine-tuned LLMs. name="words": the runs with the lists of the word 4-gram fusion (results/prompting_words)."""
    found, jobs = [], []
    for dev in sorted((RESULTS / ("prompting" if name == "plain" else f"prompting_{name}")).glob("*/*_ARTUR-dev.parquet")):
        kind, n = re.match(r"(.+)_n(\d+)_ARTUR-dev", dev.stem).groups()
        files = {c: dev.parent / f"{kind}_n{n}_{c}.parquet" for c in ["ARTUR-dev", *TESTS]}
        files = {c: f for c, f in files.items() if f.exists()}
        found.append((dev.parent.name, kind, n, list(files)))
        jobs += [(f, c, kind.split("+")[0], int(n), *([] if name == "plain" else [name])) for c, f in files.items()]
    results = iter(scored(jobs))
    for folder, kind, n, corpora in found:
        method = {"selection": "Hypothesis selection", "h2t": "H2T mapping"}.get(kind.split("+")[0], "GEC prompting")
        label = f"{folder}, N={n}" if kind in ("selection", "h2t") else f"{folder}, {kind}, N={n}"
        yield configuration(method, label, {c: next(results) for c in corpora}, name)


def salm():
    """All variants with their development WER. The chosen one was run on the test sets with the same code as on the development set (salm_test.py);
    the test outputs of the others are those of the archive, scored with and without the safety rule by rescore_archive.py."""
    archive = pickle.load(open(RESULTS / "archive_errors_speechlm.pkl", "rb"))
    for file in sorted((RESULTS / "salm_dev").glob("*.parquet")):
        files = {"ARTUR-dev": file, **{c: RESULTS / f"salm_test/{file.stem}/{c}.parquet" for c in TESTS}}
        now = all(f.exists() for f in files.values())
        jobs = [(f, c, "speech", 0) for c, f in files.items() if now or c == "ARTUR-dev"]
        c = configuration("SALM", file.stem, dict(zip([j[1] for j in jobs], scored(jobs))), archive=not now)
        runs = sorted(k for k in archive if k[0].split("/")[:2] == ["speechlm", file.stem])
        if not now and runs:  # the greedy run comes first; the later ones of the two baselines used random sampling
            c["errors"], c["errors_raw"] = ({k: v[x] for k, v in archive[runs[0]].items()} for x in ("errors", "raw"))
            c["replaced"] |= {k: v["replaced"] for k, v in archive[runs[0]].items()}
        yield c


def everything():
    configs = [greedy(), first_pass("plain", "ASR alone", "Conformer-CTC, beam 100")]
    if (HERE / "lists/4gram_clean.parquet").exists():
        configs.append(first_pass("4gram", "ASR + 4-gram", "tuned, beam 100"))
    if (HERE / "lists/words_clean.parquet").exists():
        configs.append(first_pass("words", "ASR + word 4-gram", "tuned, beam 100"))
    configs += rescoring("plain", None)
    configs += rescoring("4gram", "ASR + 4-gram + causal rescoring")
    configs += combined()
    configs += prompting()
    if (RESULTS / "prompting_words").exists():  # the same with the ten best hypotheses of the word 4-gram fusion
        use = {"H2T mapping": "mapping", "GEC prompting": "correction", "Hypothesis selection": "selection"}
        configs += [c | dict(method=f"ASR + word 4-gram + {use[c['method']]}") for c in prompting("words") if set(c["errors"]) == set(TESTS)]
    if (RESULTS / "salm_dev").exists():
        configs += salm()
    return configs


def clusters(corpus):
    entries = [json.loads(line) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    if corpus == "ARTUR":
        keys = [artur_speaker(e) for e in entries]
    elif corpus == "Sofes":
        keys = [str(e["speaker"]) for e in entries]
    elif corpus == "GVL":
        keys = [e["audio_filepath"].split("/")[-2] for e in entries]
    elif corpus == "FLEURS":
        keys = [e["text"] for e in entries]
    elif corpus == "VoxPopuli":  # speaker numbers from the annotation file of the corpus
        keys = pd.read_csv(HERE / "lists/voxpopuli_speakers.csv").speaker.astype(str).tolist()
    else:
        keys = range(len(entries))
    return pd.factorize(pd.Series(list(keys)))[0]


def resample(k, seed, draws=DRAWS):
    """Bootstrap weights in blocks of draws: how often each of the k groups is taken when k groups are drawn with replacement."""
    rng = np.random.default_rng(seed)
    for _ in range(draws // BLOCK):
        pick = rng.integers(0, k, (BLOCK, k)) + np.arange(0, BLOCK * k, k)[:, None]
        yield np.bincount(pick.ravel(), minlength=BLOCK * k).reshape(BLOCK, k).astype(np.float32)


def sums(corpus, columns, seed=0):
    """Resampled sums over the utterances of a test set, one row per draw and one column per array in `columns` (errors or words)."""
    group = clusters(corpus)
    table = np.stack([np.bincount(group, v, group.max() + 1) for v in columns], 1).astype(np.float32)
    return np.concatenate([w @ table for w in resample(len(table), [seed, TESTS.index(corpus)])]).astype(float)


def _wer_draws(job):
    corpus, errors, mask, seed = job
    x = sums(corpus, [WORDS[corpus] * mask] + [e * mask for e in errors], seed)
    return 100 * x[:, 1:].T / x[:, 0]


def bootstrap(configs, seed=0, keep=None):
    """Mean-WER draws, one row per configuration. The same resampled groups are used for all, so differences are paired."""
    jobs = [(c, [x["errors"][c] for x in configs], np.ones(len(WORDS[c]), bool) if keep is None else keep[c], seed) for c in TESTS]
    with ProcessPoolExecutor(4) as pool:
        return sum(pool.map(_wer_draws, jobs)) / len(TESTS)


def interval(x):
    return tuple(np.percentile(x, [2.5, 97.5]))


if __name__ == "__main__":
    configs = everything()
    for c in configs:
        c["complete"] = set(c["errors"]) == set(TESTS)
        c["wer"] = {k: wer(e, k) for k, e in c["errors"].items()}
        c["mean"] = float(np.mean(list(c["wer"].values()))) if c["complete"] else np.nan
        c["mean_raw"] = float(np.mean([wer(c["errors_raw"][k], k) for k in TESTS])) if c["complete"] and "errors_raw" in c else c["mean"]
    out = RESULTS / "tables"
    out.mkdir(exist_ok=True)
    table = pd.DataFrame([dict(method=c["method"], configuration=c["label"], dev=c["dev_wer"], mean=c["mean"], **c["wer"], dev_raw=c.get("dev_raw", c["dev_wer"]), mean_raw=c["mean_raw"],
                               **{f"replaced {k}": v for k, v in c.get("replaced", {}).items()}) for c in configs])
    table.to_csv(out / "all_configurations.csv", index=False)

    chosen = []
    for method in dict.fromkeys(c["method"] for c in configs):
        best = min((c for c in configs if c["method"] == method), key=lambda c: c["dev_wer"])
        if best["complete"]:
            chosen.append(best)
        else:
            print(f"NOTE: {method}: the configuration chosen on dev ({best['label']}, dev {best['dev_wer']:.3f}) has no test run yet")
    draws = bootstrap(chosen)
    winner = int(np.argmin([c["dev_wer"] for c in chosen]))
    rows = []
    for i, c in enumerate(chosen):
        lo, hi = interval(draws[i])
        dlo, dhi = interval(draws[i] - draws[winner])
        rows.append(dict(method=c["method"], configuration=c["label"], dev=c["dev_wer"], **c["wer"], mean=c["mean"], mean_low=lo, mean_high=hi,
                         gap_to_best=c["mean"] - chosen[winner]["mean"], gap_low=dlo, gap_high=dhi, dev_raw=c.get("dev_raw", c["dev_wer"]), mean_raw=c["mean_raw"]))
    main = pd.DataFrame(rows)
    main.to_csv(out / "main_table.csv", index=False)
    pickle.dump(chosen, open(out / "chosen.pkl", "wb"))
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    print(main.round(2).to_string(index=False))
