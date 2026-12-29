"""How much do the results on VoxPopuli depend on single speakers? The corpus has only 15. Each is left out in turn.
Usage: one_speaker_out.py        writes results/tables/one_speaker_out.csv"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import WORDS, first_pass

HERE = Path(__file__).resolve().parents[1]
C = "VoxPopuli"
speaker = pd.read_csv(HERE / "lists/voxpopuli_speakers.csv").speaker.astype(str).to_numpy()
get = lambda name: pickle.load(open(HERE / f"results/rescoring/{name}.pkl", "rb"))[100]["errors"][C]  # noqa: E731
errors = {"recogniser": first_pass("plain", "", "")["errors"][C], "4-gram": first_pass("4gram", "", "")["errors"][C], "SlovenianGPT": get("plain__SlovenianGPT"), "4-gram + SlovenianGPT": get("4gram__SlovenianGPT"),
          "word 4-gram": first_pass("words", "", "")["errors"][C], "word 4-gram + SlovenianGPT": pickle.load(open(HERE / "results/rescoring_combined/words__SlovenianGPT+Words-all.pkl", "rb"))["errors"][C]}
wer = lambda name, m: 100 * errors[name][m].sum() / WORDS[C][m].sum()  # noqa: E731
rows = []
for s in [None, *sorted(set(speaker), key=lambda x: -WORDS[C][speaker == x].sum())]:
    m = speaker != s
    rows.append(dict(left_out=s or "nobody", share_of_words=0 if s is None else 100 * WORDS[C][~m].sum() / WORDS[C].sum(), **{k: wer(k, m) for k in errors},
                     rescoring=wer("SlovenianGPT", m) - wer("recogniser", m), fusion=wer("4-gram", m) - wer("recogniser", m), fusion_before_rescoring=wer("4-gram + SlovenianGPT", m) - wer("SlovenianGPT", m),
                     word_fusion=wer("word 4-gram", m) - wer("recogniser", m), word_fusion_and_rescoring=wer("word 4-gram + SlovenianGPT", m) - wer("recogniser", m)))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/one_speaker_out.csv", index=False)
print(t.round(2).to_string(index=False))
print("range:", {k: (round(t[k].min(), 2), round(t[k].max(), 2)) for k in ("rescoring", "fusion", "fusion_before_rescoring", "word_fusion", "word_fusion_and_rescoring")})
