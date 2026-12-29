"""Score a long list in blocks, save after each block, and let a second job do the last part at the same time.

The first job writes <out>. A job with start > 0 scores texts[start:] into <out without .npy>.from<start>.npy. When the first job
arrives at a point where such a part begins and the part is complete, it appends the part instead of scoring it again."""
import os
from pathlib import Path

import numpy as np


def part_file(out, start):
    return Path(str(out)[: -len(".npy")] + f".from{start}.npy")


def save(path, values):
    np.save(str(path) + ".part.npy", values)
    os.replace(str(path) + ".part.npy", path)


def run(texts, out, start, block, score):
    """`score` gets a list of texts and returns one number per text."""
    target = part_file(out, start) if start else Path(out)
    known = np.load(target) if target.exists() else np.empty(0)
    while start + len(known) < len(texts):
        here = start + len(known)
        part = part_file(out, here)
        if not start and part.exists() and here + len(np.load(part, mmap_mode="r")) == len(texts):
            known = np.concatenate([known, np.load(part)])
            print(f"added {part.name}", flush=True)
        else:
            known = np.concatenate([known, score(texts[here : here + block])])
        save(target, known)
        print(f"{start + len(known)}/{len(texts)} texts saved to {target}", flush=True)
    return known
