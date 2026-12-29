"""Every comparison of two systems that the paper makes: difference of the mean WER, its 95 % interval, a two-sided p-value from the same draws
(paired cluster bootstrap, 100,000 draws), and Holm's correction over all of them. Also the differences on every test set, without correction.

The names of the systems:
  recogniser, greedy                      the recogniser with beam search and with greedy decoding
  length term                             first-pass score and a length term, without a language model (list_limits.py)
  subword fusion, word fusion             search with the subword or the word 4-gram model
  <scorer>                                rescoring of the plain lists with N = 100; "<scorer>, N=10" with shorter lists
  subword fusion + <scorer>               rescoring of the lists of the subword 4-gram fusion
  <LLM> + Words-all                       LLM and word 4-gram model together
  word fusion + <LLM>                     the same on the lists of the search with the word 4-gram model
  correction, selection, mapping, speech  the configurations chosen on the development set
  <model>, <prompt>, N=..                 a prompted or fine-tuned LLM; "without the rule": without the rule for broken answers (evaluate.guard)
  word fusion > <model>, <prompt>, N=..   the same LLM with the ten best hypotheses of the search with the word 4-gram model
  word fusion + <LLM>, N=10               rescoring of these ten hypotheses
  speech, in pieces                       the speech-augmented LLM with long recordings cut into pieces (salm_pieces.py)
  Canary: <scorer>, N=..                  the second recogniser
Usage: compare.py        after evaluate.py, same_length.py, list_limits.py, canary_rescore.py; writes results/tables/{pairs,pairs_by_set}.csv"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import TESTS, WORDS, bootstrap, first_pass, greedy, interval, prompting, sums

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "results"
ADAPTED = ("GaMS-1B", "GaMS-2B", "SlovenianGPT", "GaMS-9B", "GaMS3-12B", "GaMS-27B")
GENERAL = ("OPT-1.3B", "Gemma-2-2B", "Mistral-7B", "Llama-3.1-8B", "EuroLLM-9B", "Gemma-2-9B", "Gemma-3-12B", "Gemma-2-27B", "Gemma-3-27B", "Llama-3.1-70B")
FINALGENERAL = tuple(g for g in GENERAL if g != "Llama-3.1-70B")  # those in the final test; the 70B model was added after it
PARENTS = {"GaMS-1B": "OPT-1.3B", "GaMS-2B": "Gemma-2-2B", "SlovenianGPT": "Mistral-7B", "GaMS-9B": "Gemma-2-9B", "GaMS3-12B": "Gemma-3-12B", "GaMS-27B": "Gemma-2-27B"}
METHODS = {"GEC prompting": "correction", "Hypothesis selection": "selection", "H2T mapping": "mapping", "SALM": "speech"}
tests = lambda errors: {c: errors[c] for c in TESTS}  # noqa: E731


def load():
    """{name: {test set: errors per utterance}}"""
    out = {"recogniser": first_pass("plain", "", "")["errors"], "greedy": greedy()["errors"], "subword fusion": first_pass("4gram", "", "")["errors"]}
    if (HERE / "lists/words_clean.parquet").exists():
        out["word fusion"] = first_pass("words", "", "")["errors"]
    for k in ("10pct", "1pct", "artur", "10pct_no_penalty", "no_penalty"):
        if (RESULTS / f"fusion/words_{k}_errors.pkl").exists():
            out[f"word fusion, {k}".replace("_no_penalty", " without penalty").replace("no_penalty", "without penalty")] = tests(pickle.load(open(RESULTS / f"fusion/words_{k}_errors.pkl", "rb")))
    out["length term"] = tests(pickle.load(open(RESULTS / "length_only.pkl", "rb"))["plain", 100])
    for file in sorted((RESULTS / "rescoring").glob("*__*.pkl")):
        lists, scorer = file.stem.split("__")
        r = pickle.load(open(file, "rb"))
        if lists == "plain":
            out[scorer] = tests(r[100]["errors"])
            out |= {f"{scorer}, N={n}": tests(r[n]["errors"]) for n in (5, 10, 50)}
        elif lists == "4gram":
            out[f"subword fusion + {scorer}"] = tests(r[100]["errors"])
    out["Words-all without penalty"] = tests(pickle.load(open(RESULTS / "rescoring_no_penalty/plain__Words-all.pkl", "rb"))[100]["errors"])
    for file in sorted((RESULTS / "rescoring_combined").glob("*+Words-all.pkl")):
        lists, _, pair = file.stem.rpartition("__")
        llm = pair[: -len("+Words-all")]
        out[f"word fusion + {llm}" if lists == "words" else f"{llm} + Words-all"] = tests(pickle.load(open(file, "rb"))["errors"])
    for c in pickle.load(open(RESULTS / "tables/chosen.pkl", "rb")):
        if c["method"] in METHODS:
            out[METHODS[c["method"]]] = c["errors"]
            if c["method"] == "SALM":
                out["speech without the rule"] = c["errors_raw"]
    for c in prompting():
        if set(c["errors"]) == set(TESTS):
            out[c["label"]] = c["errors"]
            if c["method"] == "H2T mapping":
                out[c["label"] + " without the rule"] = c["errors_raw"]
    for c in prompting("words"):
        if set(c["errors"]) == set(TESTS):
            out["word fusion > " + c["label"]] = c["errors"]
    for file in sorted((RESULTS / "rescoring_combined_n10").glob("words__*+Words-all.pkl")):
        out[f"word fusion + {file.stem[7:-10]}, N=10"] = tests(pickle.load(open(file, "rb"))["errors"])
    if (RESULTS / "salm_pieces_errors.pkl").exists():
        out["speech, in pieces"] = pickle.load(open(RESULTS / "salm_pieces_errors.pkl", "rb"))
    for file in sorted((RESULTS / "rescoring_combined_no_penalty").glob("words__*+Words-all.pkl")):
        out[f"word fusion, without penalty + {file.stem[7:-10]}"] = tests(pickle.load(open(file, "rb"))["errors"])
    out["SlovenianGPT without recogniser score"] = pickle.load(open(RESULTS / "llm_only_SlovenianGPT.pkl", "rb"))
    for (s, n), e in pickle.load(open(RESULTS / "canary_errors.pkl", "rb")).items():
        out[f"Canary: {s}" + (f", N={n}" if n > 1 else "")] = e
    return out


def comparisons(systems):
    """[(kind, system, compared with)]"""
    best = next(c["label"] for c in pickle.load(open(RESULTS / "tables/chosen.pkl", "rb")) if c["method"] == "Causal rescoring").split(", N=")[0]
    out = [("Methods and the recogniser", s, "recogniser") for s in ("greedy", "length term", "subword fusion", "Words-artur", "Words-all", "word fusion", "SloBERTa", best, "correction", "selection", "mapping", "speech", f"subword fusion + {best}", f"{best} + Words-all",
                                                                     f"word fusion + {best}", "SlovenianGPT without recogniser score")]
    out += [("Methods compared with each other", a, b) for a, b in (("Words-all", "subword fusion"), ("word fusion", "Words-all"), ("SloBERTa", "subword fusion"), ("correction", "subword fusion"), ("selection", "subword fusion"), ("mapping", "Words-all"), ("mapping", best), ("word fusion", "mapping"),
                                                                    (best, "word fusion"), (f"subword fusion + {best}", best), ("subword fusion + GaMS-1B", "GaMS-1B"), (f"word fusion + {best}", f"{best} + Words-all"), (f"word fusion + {best}", best), (f"word fusion + {best}", "word fusion"),
                                                                    ("word fusion + SlovenianGPT", "SlovenianGPT"), ("word fusion + SlovenianGPT", "word fusion"), ("word fusion + SlovenianGPT", "subword fusion + SlovenianGPT"),
                                                                    *((x, y) for m in ("GaMS-1B", "EuroLLM-9B") for x, y in ((f"word fusion + {m}", m), (f"word fusion + {m}", "word fusion"), (f"word fusion + {best}", f"word fusion + {m}"))))]
    same = pd.read_csv(RESULTS / "tables/same_length.csv")
    chosen = {METHODS[c["method"]]: c["label"] for c in pickle.load(open(RESULTS / "tables/chosen.pkl", "rb")) if c["method"] in METHODS}
    out += [("Every language model and the recogniser", s, "recogniser") for s in (*ADAPTED, *GENERAL)]
    out += [("Language models and the length term alone", a, "length term") for a in (best, "Words-all")] + [("Fusion with and without an LLM afterwards", f"subword fusion + {best}", "subword fusion")]
    out += [("Longer lists", s, f"{s}, N=5") for s in (*ADAPTED, *GENERAL)] + [("Longer lists", best, f"{best}, N=50"), ("Longer lists", best, f"{best}, N=10")]
    out += [("Mapping, prompting and the speech-augmented LLM", a, b) for a, b in (("mapping", "correction"), ("mapping", "subword fusion"), ("speech, in pieces", "speech"), ("speech, in pieces", "recogniser"), ("speech without the rule", "recogniser"),
                                                                                    ("gemma-3-27b-it, one-shot-gec+scores, N=10", best), ("gemma-3-27b-it, one-shot-gec+scores, N=10", "Gemma-3-27B"))]
    out += [("Mapping without the rule for broken answers", f"{r.configuration} without the rule", f"{r.llm}, N={r.N}") for r in same.itertuples() if r.method == "H2T mapping"]
    other = [f"word fusion > {r.configuration}" for r in same.itertuples() if f"word fusion > {r.configuration}" in systems]
    out += [("LLMs that write or select, with the lists of the word 4-gram fusion", x, y) for x in other for y in ("word fusion", f"word fusion + {best}", f"word fusion + {best}, N=10", x[len("word fusion > "):])]
    out += [("Rescoring of short lists of the word 4-gram fusion", f"word fusion + {best}, N=10", y) for y in ("word fusion", f"word fusion + {best}")]
    prompt = {(r.llm, r.method): r.configuration for r in same.itertuples()}
    out += [("Prompting an adapted LLM and its parent", prompt.get((a, m), f"{a} {m}"), prompt.get((PARENTS[a], m), f"{PARENTS[a]} {m}")) for a in ("GaMS-9B", "GaMS3-12B") for m in ("GEC prompting", "Hypothesis selection")]
    out += [("Prompting Gemma 3 27B and Llama 3.3 70B, and the adapted LLMs", prompt.get((g, m), f"{g} {m}"), prompt.get((a, m), f"{a} {m}")) for g in ("Gemma-3-27B", "Llama-3.1-70B") for a in ("GaMS-9B", "GaMS3-12B") for m in ("GEC prompting", "Hypothesis selection")]
    out += [("LLMs after word 4-gram fusion and the fusion alone", f"word fusion + {s}", "word fusion") for s in (*ADAPTED, *GENERAL)] + [("LLMs after word 4-gram fusion and the best LLM after the plain search", "word fusion + EuroLLM-9B", "SlovenianGPT")]
    out += [("Same LLM family and same number of hypotheses", r.configuration, f"{r.llm}, N={r.N}") for r in same.itertuples()]
    prompted = [r for r in same.itertuples() if r.method != "H2T mapping" and r.configuration not in chosen.values()]  # the best prompt of every other LLM
    out += [("Best prompts of the other LLMs and subword 4-gram fusion", r.configuration, "subword fusion") for r in prompted]
    out += [("Second best LLM on the development set and the chosen one", min((r for r in prompted if r.method == m), key=lambda r: r.dev).configuration, METHODS[m]) for m in ("GEC prompting", "Hypothesis selection")]
    out += [("Adapted LLMs and their parents", a, b) for a, b in PARENTS.items()]
    out += [("Adapted LLMs and their parents after word 4-gram fusion", f"word fusion + {a}", f"word fusion + {b}") for a, b in PARENTS.items()]
    out += [("Other pairs of adapted and general LLMs", a, b) for a in ADAPTED for b in GENERAL if PARENTS[a] != b]
    out += [("LLMs of different size", a, b) for a, b in (("Llama-3.1-70B", "Llama-3.1-8B"), ("GaMS-9B", "GaMS-2B"), ("GaMS-27B", "GaMS-9B"), ("GaMS-27B", "GaMS-2B"), ("Gemma-2-9B", "Gemma-2-2B"), ("Gemma-2-27B", "Gemma-2-9B"), ("Gemma-2-27B", "Gemma-2-2B"), ("Gemma-3-27B", "Gemma-3-12B"), ("GaMS-9B", "GaMS-1B"), ("GaMS-27B", "GaMS-1B"),
                                                          ("SlovenianGPT", "GaMS-1B"), ("SlovenianGPT", "GaMS-9B"), ("GaMS-27B", "SlovenianGPT"), ("GaMS3-12B", "SlovenianGPT"), ("GaMS3-12B", "GaMS-9B"), ("EuroLLM-9B", "Gemma-3-27B"), ("EuroLLM-9B", "Llama-3.1-70B"), ("EuroLLM-9B", "Llama-3.1-8B"))]
    out += [("LLMs and word 4-gram rescoring", s, "Words-all") for s in (*ADAPTED, *GENERAL)]
    out += [("LLMs and word 4-gram fusion", s, "word fusion") for s in (*ADAPTED, *GENERAL)]
    out += [("General LLMs and word 4-gram fusion without the penalty", s, "word fusion, without penalty") for s in GENERAL]
    out += [("General LLMs and word 4-gram fusion with a tenth of the text", s, "word fusion, 10pct") for s in GENERAL]
    out += [("General LLMs and subword 4-gram fusion", s, "subword fusion") for s in GENERAL]
    out += [("Word 4-gram fusion by the amount of text", a, b) for a, b in (("word fusion", "word fusion, without penalty"), ("word fusion, without penalty", "Words-all"), ("word fusion, without penalty", "Words-all without penalty"), (f"word fusion + {best}", f"word fusion, without penalty + {best}"), (f"word fusion, without penalty + {best}", best), ("word fusion, 10pct", "word fusion, 10pct without penalty"), ("word fusion, 1pct", "recogniser"), ("word fusion", "word fusion, 10pct"), ("word fusion, 10pct", "word fusion, 1pct"), ("word fusion, 1pct", "word fusion, artur"), ("word fusion, artur", "subword fusion"))]
    out += [("LLM and word 4-gram model together, and the LLM alone", f"{s} + Words-all", s) for s in (*ADAPTED, *GENERAL)]
    out += [("LLM and word 4-gram model together, and the 4-gram model alone", f"{s} + Words-all", "Words-all") for s in (*ADAPTED, *GENERAL)]
    canary = {s: n for s, n in pd.read_csv(RESULTS / "tables/canary.csv").dropna(subset="alpha").sort_values("dev").groupby("system", sort=False).N.first().items()}
    name = lambda s: f"Canary: {s}, N={canary[s]}"  # noqa: E731
    llms = [s for s in canary if s != "length only"]
    out += [("Second recogniser", name("length only"), "Canary: greedy")] + [("Second recogniser", name(s), name("length only")) for s in llms] + [("Second recogniser", name(s), "Canary: greedy") for s in llms if s == "SlovenianGPT"]
    out += [("Second recogniser, ten hypotheses for all", f"Canary: {a}, N=10", f"Canary: {b}, N=10") for a, b in (*((s, "length only") for s in llms), ("GaMS-9B", "Gemma-2-9B"))] + [("Second recogniser, longer lists", f"Canary: SlovenianGPT, N={n}", "Canary: SlovenianGPT, N=10") for n in (20, 40)]
    out += [("Second recogniser", name(a), name(b)) for a, b in (("GaMS-9B", "Gemma-2-9B"), ("SlovenianGPT", "GaMS-1B"), *((s, "Words-all") for s in llms if s != "Words-all")) if a in canary and b in canary]
    seen, kept, missing = set(), [], set()
    for kind, a, b in out:
        if a in systems and b in systems:
            pair = frozenset(b"".join(np.asarray(systems[x][c], np.int64).tobytes() for c in TESTS) for x in (a, b))  # one system can have two names, and the same pair the other way round is not a new comparison
            if len(pair) < 2 or pair in seen:
                if len(pair) == 2:
                    print("the same comparison again, left out:", a, "|", b)
                continue
            seen.add(pair)
            kept.append((kind, a, b))
        else:
            missing |= {a, b} - set(systems)
    if missing:
        print("NOTE: still missing", sorted(missing))
    return kept, best


if __name__ == "__main__":
    systems = load()
    pairs, best = comparisons(systems)
    names = sorted({x for _, a, b in pairs for x in (a, b)})
    draws = bootstrap([dict(errors=systems[n]) for n in names])
    mean = {n: np.mean([100 * systems[n][c].sum() / WORDS[c].sum() for c in TESTS]) for n in names}
    rows = []
    for kind, a, b in pairs:
        d = draws[names.index(a)] - draws[names.index(b)]
        lo, hi = interval(d)
        p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (len(d) + 1))
        rows.append(dict(kind=kind, system=a, against=b, wer=mean[a], wer_against=mean[b], difference=mean[a] - mean[b], low=lo, high=hi, p=p))
    table = pd.DataFrame(rows).sort_values("p", kind="stable")
    table["holm"] = np.minimum(1, np.maximum.accumulate(table.p.to_numpy() * np.arange(len(table), 0, -1)))
    table["different"] = table.holm < 0.05
    table = table.sort_index()
    table.to_csv(RESULTS / "tables/pairs.csv", index=False)
    pd.set_option("display.width", 220)
    print(table[["system", "against", "wer", "wer_against", "difference", "low", "high", "p", "holm", "different"]].round(4).to_string(index=False))
    print(len(table), "comparisons,", int((~table.different).sum()), "not significant; best LLM", best)

    per_set = [(a, b) for a, b in ((best, "recogniser"), ("SlovenianGPT", "recogniser"), ("Words-all", "recogniser"), ("word fusion", "recogniser"), ("SloBERTa", "recogniser"), ("correction", "recogniser"), ("selection", "recogniser"), ("mapping", "recogniser"), ("speech", "recogniser"),
                                   ("subword fusion", "recogniser"), (f"subword fusion + {best}", best), (f"word fusion + {best}", best), (f"word fusion + {best}", "word fusion"), *PARENTS.items(), (best, "Words-all"), (best, "word fusion"), ("mapping", best)) if a in systems and b in systems]
    per_set = list(dict.fromkeys(per_set))
    used, rows = sorted({x for p in per_set for x in p}), []
    for c in TESTS:
        x = sums(c, [WORDS[c]] + [systems[s][c] for s in used])
        for a, b in per_set:
            u, v = x[:, 1 + used.index(a)], x[:, 1 + used.index(b)]
            lo, hi = interval(100 * (u - v) / x[:, 0])
            rel = interval(100 * (u / v - 1))
            ea, eb = systems[a][c].sum(), systems[b][c].sum()
            rows.append(dict(system=a, against=b, corpus=c, difference=100 * (ea - eb) / WORDS[c].sum(), low=lo, high=hi, relative=100 * (ea / eb - 1), relative_low=rel[0], relative_high=rel[1]))
    pd.DataFrame(rows).to_csv(RESULTS / "tables/pairs_by_set.csv", index=False)
