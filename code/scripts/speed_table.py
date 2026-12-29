"""Combine the stage times of speed.py and speed_vllm.py into RTFx and delay for every method and language model.

  RTFx    seconds of audio / seconds of computing, all 1,200 utterances in batches; the median time of every stage, stages added
  delay   seconds from the end of an utterance to its transcript, 600 utterances one by one; stages added per utterance, then the median
Several folders are measurements in separate jobs on the same computer: all batch times of a stage count together, and its delay for an utterance is the
mean over the jobs in which it was measured. The methods are the configurations of the main table (results/tables/chosen.pkl).

The plain search and the search with the word 4-gram model were timed with tools/word_beam. Without a model it gives the same hypotheses as the decoder
of OpenSeq2Seq, which made our lists, and it is faster. The search with the subword 4-gram model exists only in OpenSeq2Seq.

The rule for broken answers of the speech-augmented LLM needs the list of the recogniser, so the recogniser and the search count for this system as well.

Usage: speed_table.py [folder,folder,...]        default speed_d,speed_e (third round; those that exist); speed_a to speed_c are older measurements,
in which the search ended before the merging of equal texts
Writes results/tables/speed_{methods,models,stages}.csv and speed_chain.json"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
TABLES = HERE / "results/tables"
names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["speed_d", "speed_e"]
folders = [HERE / "results" / n for n in names if (HERE / "results" / n).exists()]
sample = json.load(open(HERE / "work/speed_sample.json"))
AUDIO = sum(s["duration"] for s in sample)
seconds = np.array([s["duration"] for s in sample if s["single"]])
runs = [{f.stem: json.load(open(f)) for f in d.glob("*.json") } for d in folders]
assert len({d["node"] for r in runs for d in r.values()}) == 1 and len({d["gpu"] for r in runs for d in r.values()} - {"none"}) == 1, "stages come from different machines"
measured = {s for r in runs for s in r}
chosen = {c["method"]: c["label"] for c in pickle.load(open(TABLES / "chosen.pkl", "rb"))}


def scorer(method, lists=""):
    """Stage of rescoring in a configuration. The time on the lists of a fusion was measured for some LLMs; for the others, that on the plain lists is taken."""
    label, n = chosen[method].split(", N=")
    own = f"{label.split('+')[0]}{lists}_n{n}"
    return own if own in measured else f"{label.split('+')[0]}_n{n}"


def written(method):
    """Stage of a prompted, fine-tuned or speech-augmented LLM."""
    label = chosen[method]
    if method == "SALM":
        return "salm" if label == "conformer-gams-9b-adapter-d2048" else f"salm_{label}"
    folder, *kind, _ = label.split(", ")
    return f"{folder}_{kind[0] if kind else 'h2t' if 'h2t' in folder else 'selection'}"


SEARCH = "beam_program_without_model"
METHODS = {"ASR greedy": ["recogniser", "greedy"], "ASR alone": ["recogniser", SEARCH], "ASR alone, OpenSeq2Seq": ["recogniser", "beam"], "ASR alone, OpenSeq2Seq without early stop": ["recogniser", "beam_without_early_stop"], "ASR + 4-gram": ["recogniser", "beam_4gram"],
           "N-gram rescoring": ["recogniser", SEARCH, "Words-all_n100"], "ASR + word 4-gram": ["recogniser", "beam_words"]}
for m, before, stage in (("Masked rescoring", ["recogniser", SEARCH], lambda m: [scorer(m)]), ("Causal rescoring", ["recogniser", SEARCH], lambda m: [scorer(m)]), *((m, ["recogniser", SEARCH], lambda m: [written(m)]) for m in ("GEC prompting", "Hypothesis selection", "H2T mapping")),
                         ("SALM", ["recogniser", SEARCH], lambda m: [written(m)]), ("ASR + 4-gram + causal rescoring", ["recogniser", "beam_4gram"], lambda m: [scorer(m, "_4gram")]), ("N-gram and causal rescoring", ["recogniser", SEARCH], lambda m: [scorer(m), "Words-all_n100"]),
                         ("ASR + word 4-gram + causal rescoring", ["recogniser", "beam_words"], lambda m: [scorer(m, "_words")]),
                         ("ASR + word 4-gram + mapping", ["recogniser", "beam_words"], lambda m: [written(m) + "_words"]),
                         ("ASR + word 4-gram + correction", ["recogniser", "beam_words"], lambda m: [written(m) + "_words"]), ("ASR + word 4-gram + selection", ["recogniser", "beam_words"], lambda m: [written(m) + "_words"])):  # in the last one, the scores of the 4-gram model are known from the search
    if m in chosen:
        METHODS[m] = before + stage(m)
    else:
        print(f"NOTE: {m} has no complete configuration yet")
METHODS["ASR + word 4-gram + causal rescoring, N=10"] = ["recogniser", "beam_words", "SlovenianGPT_words_n10"]
LMS = ["SloBERTa", "GaMS-1B", "GaMS-2B", "SlovenianGPT", "GaMS-9B", "GaMS3-12B", "GaMS-27B", "OPT-1.3B", "Gemma-2-2B", "Mistral-7B", "Llama-3.1-8B", "EuroLLM-9B", "Gemma-2-9B", "Gemma-3-12B", "Gemma-2-27B", "Gemma-3-27B", "Words-all"]


def row(parts, use=runs):
    jobs = {p: [r[p] for r in use if p in r] for p in parts}
    if not all(jobs.values()):
        return None
    delay = np.sum([np.mean([x["single"] for x in jobs[p]], axis=0) for p in parts], axis=0)
    assert len(delay) == len(seconds)
    batch = sum(np.median(np.concatenate([x["batch"] for x in jobs[p]])) for p in parts)
    memory = {p: [x["gpu_memory_gb"] for x in jobs[p] if x.get("gpu_memory_gb")] for p in parts if not p.startswith(("beam", "Words", "greedy"))}  # stages on the GPU
    memory = [max(m) if m else np.nan for m in memory.values()]  # unknown for the stages of the first round
    return dict(rtfx=AUDIO / batch, delay=np.median(delay), delay95=np.percentile(delay, 95), delay_long=np.median(delay[seconds > 15]), slower_than_speech=100 * np.mean(delay > seconds), measurements=min(map(len, jobs.values())), gpu_memory_gb=float(np.max(memory)), stages=" + ".join(parts))


def table(rows, file):
    t = pd.DataFrame([dict(name=k) | v for k, v in rows.items() if v]).set_index("name")
    t.to_csv(TABLES / file)
    print(t.round(3).to_string(), "\n")


print(f"{len(sample)} utterances, {AUDIO / 3600:.2f} h; folders {[d.name for d in folders]}")
for m, p in METHODS.items():
    if not row(p):
        print(f"NOTE: {m}: not measured yet ({' + '.join(x for x in p if x not in measured)})")
table({m: row(p) for m, p in METHODS.items()}, "speed_methods.csv")
table({f"{m} N={n}": row(["recogniser", SEARCH, f"{m}_n{n}"]) for m in LMS for n in (100, 10)} | {f"{m} tree": row(["recogniser", SEARCH, f"{m}_tree_n100"]) for m in LMS}, "speed_models.csv")
stages = []
for s in sorted(measured):
    use = [r[s] for r in runs if s in r]
    middle, memory = [np.median(x["batch"]) for x in use], [x["gpu_memory_gb"] for x in use if x.get("gpu_memory_gb")]
    stages.append(dict(stage=s, rtfx=AUDIO / np.median(np.concatenate([x["batch"] for x in use])), median_ms=1000 * np.median(np.mean([x["single"] for x in use], axis=0)), spread_within=max(100 * (max(x["batch"]) / min(x["batch"]) - 1) for x in use), measurements=len(use),
                       difference_between=100 * (max(middle) / min(middle) - 1), gpu_memory_gb=max(memory, default=np.nan), same_as_paper=np.mean([x["same_as_paper"] for x in use if "same_as_paper" in x] or [np.nan])))
stages = pd.DataFrame(stages)
stages.to_csv(TABLES / "speed_stages.csv", index=False)
print(stages.round(2).to_string(index=False))
for m, p in METHODS.items():
    each = [row(p, [r]) for r in runs]
    if sum(map(bool, each)) > 1:
        print(f"{m:34s} RTFx " + " / ".join(f"{e['rtfx']:.0f}" for e in each if e) + "   delay " + " / ".join(f"{e['delay']:.3f}" for e in each if e))
chain = {}
for r in runs:  # everything in one process against the sum of the separate stages of the same job
    for s in [x for x in r if x.startswith("chain_")]:
        parts = ["recogniser", "beam_words", f"{s[6:-7]}_words_n100"] if s.endswith("_fusion") else ["recogniser", SEARCH, f"{s[6:]}_n100"]
        if all(p in r for p in parts):
            chain.setdefault(s[6:], []).append((r[s]["single"], np.sum([r[p]["single"] for p in parts], axis=0), r[s].get("gpu_memory_gb")))
# as in the other tables: mean over the jobs for every utterance, then the median
chain = {k: dict(chain=float(np.median(np.mean([x[0] for x in v], axis=0))), stages=float(np.median(np.mean([x[1] for x in v], axis=0))), gpu_memory_gb=max(x[2] for x in v), jobs=len(v)) for k, v in chain.items()}
json.dump(chain, open(TABLES / "speed_chain.json", "w"), indent=1)
print("one process and sum of the stages:", chain)
