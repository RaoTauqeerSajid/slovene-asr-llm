"""ROG-dialog 2.0 -> utterances for the final test (rules in final_test/PLAN.md). Writes data/wav/*.wav (16 kHz, mono) and data/rog.nemo in work/round4/rogroot."""
import glob, json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
sys.path.insert(0, "scripts")
from scoring import clean
SRC, OUT = Path("data_new/rog/exb/ROG-Dialog-2.0"), Path("work/round4/rogroot")
MAX = 15.0
rows, left_out, total = [], {"overlap": 0.0, "nobody": 0.0, "no words": 0.0, "shorter than 0.2 s": 0.0}, 0.0
for f in sorted((SRC / "TRS").glob("*-std.trs")):
    root, name = ET.parse(f).getroot(), f.name.replace("-std.trs", "")
    who = {s.get("id"): s.get("name") for s in root.iter("Speaker")}
    audio, rate = sf.read(next(SRC.rglob(f"{name}.wav")), dtype="float32", always_2d=True)
    audio = audio.mean(1); g = np.gcd(rate, 16000); audio = resample_poly(audio, 16000 // g, rate // g).astype("float32")
    for t in root.iter("Turn"):
        a, b, speakers = float(t.get("startTime")), float(t.get("endTime")), (t.get("speaker") or "").split(); total += b - a
        if len(speakers) != 1:
            left_out["overlap" if speakers else "nobody"] += b - a; continue
        marks, texts = [], []
        for e in t:
            if e.tag == "Sync": marks.append(float(e.get("time"))); texts.append("")
            texts[-1] += " " + (e.tail or "")
        marks.append(b); parts = []  # neighbouring stretches between two time marks are joined up to 15 seconds
        for s, e, x in zip(marks, marks[1:], texts):
            if parts and e - parts[-1][0] <= MAX: parts[-1] = (parts[-1][0], e, parts[-1][2] + " " + x)
            else: parts.append((s, e, x))
        for s, e, x in parts:
            x = " ".join(x.replace("+", " ").split())
            if not clean(x): left_out["no words"] += e - s; continue
            if e - s < 0.2: left_out["shorter than 0.2 s"] += e - s; continue
            p = OUT / f"data/wav/{name}_{round(s * 1000):08d}.wav"; y = audio[round(s * 16000):round(e * 16000)]; sf.write(p, y, 16000, subtype="PCM_16")
            rows.append(dict(audio_filepath="/paper/" + str(p.relative_to(OUT)), duration=len(y) / 16000, text=x, speaker=who[speakers[0]], conversation=name))
with open(OUT / "data/rog.nemo", "w", encoding="utf-8") as h: h.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
d = np.array([r["duration"] for r in rows]); w = np.array([len(clean(r["text"]).split()) for r in rows])
print(len(rows), "utterances", round(d.sum() / 3600, 2), "h", w.sum(), "words", len({r["speaker"] for r in rows}), "speakers", len({r["conversation"] for r in rows}), "conversations; recordings", round(total / 3600, 2), "h; left out (h):", {k: round(v / 3600, 3) for k, v in left_out.items()})
print("seconds 0/5/50/95/99/100 %:", np.percentile(d, [0, 5, 50, 95, 99, 100]).round(1), "words median", np.median(w), "longer than 30 s:", (d > 30).sum()); print([r["text"] for r in rows[:5]])
