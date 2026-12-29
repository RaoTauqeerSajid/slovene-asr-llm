"""Does this container reproduce the archived winning run? First 100 Common Voice utterances, 100 hypotheses each.

  smoke_test.py thesis    run the thesis's own CausalReScorer class on the raw thesis lists
  smoke_test.py compare   compare it with the archive, and compare llm_score.py with it
"""
import csv
import sys
from itertools import islice

import numpy as np
import pandas as pd

sys.path.insert(0, "/home_ro/slollmasr")
N, BEAM, ALPHA, BETA = 100, 100, 0.826, 0.520
SET = "commonvoice/v18.0/nemo/clean/all"
LISTS = f"/home_ro/beams/original/{SET}/preds_out_width100_alpha1.0_beta0.0.tsv"
ARCHIVE = f"/home_ro/exp/causal-rescore/SlovenianGPT/2025-08-24___14-25-54_307/results/{SET}/gordicaleksa_SlovenianGPT_100.tsv"
WORK = "/paper/results/smoke"

rows = [line.rstrip("\n").rsplit("\t", 1) for line in islice(open(LISTS, encoding="utf-8"), N * BEAM)]
texts, asr = [r[0] for r in rows], np.array([float(r[1]) for r in rows])
archive = list(islice(csv.DictReader(open(ARCHIVE, encoding="utf-8", newline=""), delimiter="\t"), N))
refs = [r["ground_truth"] for r in archive]
length = np.array([len(t) for t in texts])

if sys.argv[1] == "thesis":
    from pathlib import Path

    from rescoring.causal.causal_rescorer import CausalReScorer
    from torch_datasets.hypotheses_dataset import HypothesesDataset

    Path(WORK).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"text": texts}).to_parquet(f"{WORK}/texts.parquet")
    frame = pd.DataFrame({"text": texts, "score": asr})
    scores, _, _ = CausalReScorer("gordicaleksa/SlovenianGPT", "mistralai/Mistral-7B-v0.1", 32).run(HypothesesDataset(frame, refs), ALPHA, BETA)
    np.save(f"{WORK}/thesis_total.npy", np.array(scores))
else:
    from scoring import word_errors  # rapidfuzz on word lists; text here is scored exactly as in the thesis

    words = sum(len(r.split()) for r in refs)

    def report(name, total):
        best = total.reshape(N, BEAM).argmax(1)
        same = sum(int(r["asr+llm_best_index"]) % BEAM == b for r, b in zip(archive, best))
        errors = sum(word_errors(r, texts[i * BEAM + b]) for i, (r, b) in enumerate(zip(refs, best)))
        print(f"{name:34s} thesis-style WER {100 * errors / words:.3f}% ({errors} errors), same choice as archive {same}/{N}")

    base = sum(word_errors(r, texts[i * BEAM]) for i, r in enumerate(refs))
    print(f"reference words {words}; ASR 1-best {100 * base / words:.3f}% ({base} errors); archive target 2.609% (15 errors)")
    thesis = np.load(f"{WORK}/thesis_total.npy")
    archived = np.array([float(r["asr+llm_score"]) for r in archive])
    report("thesis class, this container", thesis)
    print("  largest |best score - archived best score|:", np.abs(thesis.reshape(N, BEAM).max(1) - archived).max().round(4))
    llm = (thesis - asr - BETA * length) / ALPHA
    for name in ("bf16", "fp32"):
        mine = np.load(f"{WORK}/mine_{name}.npy")
        report(f"llm_score.py, {name} log-softmax", asr + ALPHA * mine + BETA * length)
        d = np.abs(mine - llm)
        print(f"  |LLM score - thesis class|: mean {d.mean():.4f}, 99th percentile {np.quantile(d, 0.99):.4f}, max {d.max():.4f}")
