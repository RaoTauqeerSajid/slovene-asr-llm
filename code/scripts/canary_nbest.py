"""N-best lists of a second recogniser that is not CTC: Canary-1B-v2, an encoder-decoder model that writes one token after the other.

Beam search of NeMo without punctuation. The score of a hypothesis is the sum of its token log-probabilities, without a length penalty.
Usage: canary_nbest.py --sets ARTUR-dev[,...] [--beam 40] [--len-pen 0] [--limit N] [--out folder] [--batch 16]
Writes <out>/<set>.parquet with columns utt, rank, score, text (raw text)."""
import argparse
import glob
import json
import time
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf, open_dict

from asr_baselines import SETS

PAPER = Path("/paper")


def load(beam, len_pen):
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.restore_from(glob.glob(str(PAPER / "models/canary-1b-v2/*.nemo"))[0], map_location="cuda").eval()
    decoding = OmegaConf.create(OmegaConf.to_container(model.cfg.decoding, resolve=True))
    with open_dict(decoding):
        decoding.strategy = "beam"
        decoding.beam.beam_size = beam
        decoding.beam.length_penalty = len_pen
        decoding.beam.return_best_hypothesis = False
    model.change_decoding_strategy(decoding)
    return model


def main(a):
    model = load(a.beam, a.len_pen)
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(","):
        target = folder / f"{name}.parquet"
        if target.exists():
            continue
        entries = [json.loads(line) for line in open(SETS[name], encoding="utf-8")]
        ids = list(range(len(entries)))[: a.limit]
        ids.sort(key=lambda i: entries[i]["duration"])  # equal lengths share a batch
        start = time.time()
        out = model.transcribe([entries[i]["audio_filepath"] for i in ids], batch_size=a.batch, num_workers=8, verbose=False, return_hypotheses=True, source_lang="sl", target_lang="sl", pnc="no")
        if isinstance(out, tuple):
            out = out[0]
        rows = []
        for i, x in zip(ids, out, strict=True):
            hyps = getattr(x, "n_best_hypotheses", x if isinstance(x, list) else [x])
            rows += [(i, float(h.score), h.text) for h in hyps]
        f = pd.DataFrame(rows, columns=["utt", "score", "text"]).sort_values(["utt", "score"], ascending=[True, False], kind="stable")
        f.insert(1, "rank", f.groupby("utt").cumcount())
        f.to_parquet(target, index=False)
        hours = sum(entries[i]["duration"] for i in ids) / 3600
        print(f"{name}: {len(ids)} utterances, {len(f)} hypotheses, {hours:.2f} h in {time.time() - start:.0f} s on {torch.cuda.get_device_name()}", flush=True)
        print(f.head(3).to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sets", default=",".join(SETS))
    p.add_argument("--beam", type=int, default=40)  # the width of the paper
    p.add_argument("--len-pen", type=float, default=0.0)
    p.add_argument("--limit", type=int)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--out", default="/paper/lists/canary")
    main(p.parse_args())
