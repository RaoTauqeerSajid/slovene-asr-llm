"""Cut the test utterances of more than 15 s into pieces of about 15 s or less, at pauses, for the speech-augmented LLM (salm_test.py --pieces).

A pause is a run of frames in which the recogniser puts out only blanks. A piece that is too long is cut in the middle of the longest pause between
25 % and 75 % of its length, and this is repeated until every piece is short enough. References play no part.
Usage: cut_long.py        writes work/pieces/*.wav and work/pieces/pieces.nemo (paths as seen in the container)"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluate import TESTS
from make_lists import DATA, MANIFESTS

HERE = Path(__file__).resolve().parents[1]
LIMIT, FRAME, BLANK = 15.0, 0.04, 128
folder = HERE / "work/pieces"
folder.mkdir(exist_ok=True)


def cuts(blank, a, b):
    """Frames a..b (end excluded) as a list of pieces."""
    if (b - a) * FRAME <= LIMIT:
        return [(a, b)]
    lo, hi = a + (b - a) // 4, b - (b - a) // 4
    best, run = (0, (lo + hi) // 2), 0
    for i in range(lo, hi):
        run = run + 1 if blank[i] else 0
        best = max(best, (run, i - run // 2), key=lambda x: x[0])
    return cuts(blank, a, best[1]) + cuts(blank, best[1], b)


rows, count, pauses = [], 0, []
for corpus in TESTS:
    entries = [json.loads(line) for line in open(MANIFESTS[corpus], encoding="utf-8")]
    frames, offsets = np.load(HERE / f"logprobs/{corpus}.npy", mmap_mode="r"), np.load(HERE / f"logprobs/{corpus}.offsets.npy")
    for u, e in enumerate(entries):
        if e["duration"] <= LIMIT:
            continue
        count += 1
        blank = np.asarray(frames[offsets[u] : offsets[u + 1]]).argmax(1) == BLANK
        audio, rate = sf.read(e["audio_filepath"].replace("/dataset", str(DATA)), dtype="float32")  # some files hold floating-point samples
        assert rate == 16000
        parts = cuts(blank, 0, len(blank))
        for k, (a, b) in enumerate(parts):
            part = audio[round(a * FRAME * rate) : len(audio) if k == len(parts) - 1 else round(b * FRAME * rate)]
            name = f"{corpus}_{u:05d}_{k}.wav"
            sf.write(folder / name, part, rate, subtype="PCM_16")
            rows.append(dict(audio_filepath=f"/paper/work/pieces/{name}", duration=len(part) / rate, text="", set=corpus, utt=u, piece=k))
with open(folder / "pieces.nemo", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
d = np.array([r["duration"] for r in rows])
print(f"{count} utterances over {LIMIT:.0f} s, {len(rows)} pieces, {d.min():.1f} to {d.max():.1f} s, median {np.median(d):.1f} s, {d.sum() / 3600:.1f} h")
