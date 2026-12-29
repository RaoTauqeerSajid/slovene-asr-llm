"""CTC beam search with the thesis decoder (OpenSeq2Seq), from the cached 32-bit log-probabilities.

  beam_decode.py lists --name plain   --widths 5,10,50,100                          all sets, full N-best lists
  beam_decode.py lists --name 4gram   --widths 100 --lm FILE --alpha A --beta B
  beam_decode.py lists --name plain_stop --widths 100 --lm FILE --alpha 0 --beta 0   search without a language model, but with the early stop: the
                                                                                    decoder skips weak prefixes only if a scorer is attached
  beam_decode.py sweep --lm FILE --alphas 0.5,1,... --betas 0,0.5,... --width 10     1-best WER on ARTUR dev
                 --merged   first hypothesis after cleaning and merging, as in make_lists.py

Lists go to /paper/lists/<name>/<set>_width<W>.parquet with columns utt, rank, score, text (raw text, symbols included).
The returned score already contains alpha * log10 P(LM) + beta * (number of subwords), as in the thesis.
"""
import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from scoring import clean, word_errors

PAPER = Path("/paper")
OFFSET = 100
VOCAB_SIZE = 128  # the blank follows as index 128
SETS = {
    "ARTUR-dev": "/home_ro/manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo",
    "ARTUR": "/dataset/artur/v1.0/nemo/test.nemo",
    "CV": "/dataset/commonvoice/v18.0/nemo/clean/all.nemo",
    "FLEURS": "/dataset/fleurs/nemo/clean/all.nemo",
    "GVL": "/dataset/GVL/v4.2/nemo/all.nemo",
    "Sofes": "/dataset/Sofes/v1.0/nemo/all.nemo",
    "VoxPopuli": "/dataset/voxpopuli/nemo/clean/all.nemo",
}
_scorers, _data, _tokenizer = {}, {}, None


def log_probs(name):
    if name not in _data:
        _data[name] = (np.load(PAPER / f"logprobs/{name}.npy", mmap_mode="r"), np.load(PAPER / f"logprobs/{name}.offsets.npy"))
    return _data[name]


def scorer(lm, alpha, beta):
    from ctc_decoders import Scorer

    if lm is None:
        return None
    if lm not in _scorers:
        _scorers[lm] = Scorer(alpha, beta, model_path=lm, vocabulary=[chr(i + OFFSET) for i in range(VOCAB_SIZE)])
    _scorers[lm].reset_params(alpha, beta)
    return _scorers[lm]


def to_text(coded):
    global _tokenizer
    if _tokenizer is None:
        import sentencepiece

        _tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(PAPER / "models/asr_tokenizer.model"))
    return _tokenizer.decode([ord(c) - OFFSET for c in coded])


def decode(task):
    from ctc_decoders import ctc_beam_search_decoder

    name, ids, width, lm, alpha, beta, best_only = task
    frames, offsets = log_probs(name)
    vocab = [chr(i + OFFSET) for i in range(VOCAB_SIZE)]
    ext = scorer(lm, alpha, beta)
    out = []
    for i in ids:
        x = np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float64)
        probs = np.exp(x)
        probs /= probs.sum(-1, keepdims=True)
        beams = ctc_beam_search_decoder(probs, vocab, beam_size=width, cutoff_prob=1.0, cutoff_top_n=40, ext_scoring_func=ext)
        out.append((i, [(s, to_text(t)) for s, t in (beams[:1] if best_only else beams)]))
    return out


def merged_best(beams):
    """First hypothesis after cleaning, when the probabilities of equal transcripts are added (as in make_lists.py)."""
    total = {}
    for s, t in beams:
        t = clean(t)
        total[t] = np.logaddexp(total[t], s) if t in total else s
    return max(total, key=total.get)


def decode_merged(task):
    return [(i, merged_best(beams)) for i, beams in decode(task)]


def chunks(name, size):
    # Longest first, so no single worker is left with the long files at the end.
    offsets = log_probs(name)[1]
    order = np.argsort(-(offsets[1:] - offsets[:-1]), kind="stable").tolist()
    return [order[i : i + size] for i in range(0, len(order), size)]


def references(name):
    return [clean(json.loads(line)["text"]) for line in open(SETS[name], encoding="utf-8")]


def lists(args, pool):
    import pandas as pd

    for name in args.sets.split(",") if args.sets else SETS:
        refs = references(name)
        for width in map(int, args.widths.split(",")):
            start, result = time.time(), {}
            tasks = [(name, ids, width, args.lm, args.alpha, args.beta, False) for ids in chunks(name, 4)]
            for part in pool.imap_unordered(decode, tasks):
                result.update(part)
            rows = [(i, r, s, t) for i in range(len(refs)) for r, (s, t) in enumerate(result[i])]
            folder = PAPER / "lists" / args.name
            folder.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(rows, columns=["utt", "rank", "score", "text"])
            assert np.isfinite(frame.score).all(), (name, width)
            frame.to_parquet(folder / f"{name}_width{width}.parquet", index=False)
            errors = sum(word_errors(r, clean(result[i][0][1])) for i, r in enumerate(refs))
            words = sum(len(r.split()) for r in refs)
            print(f"{args.name} {name} width {width}: {len(rows)} hypotheses, 1-best WER {100 * errors / words:.3f}, "
                  f"lowest score {frame.score.min():.1f}, {time.time() - start:.0f} s", flush=True)


def sweep(args, pool):
    refs = references("ARTUR-dev")
    words = sum(len(r.split()) for r in refs)
    grid = list(itertools.product(map(float, args.alphas.split(",")), map(float, args.betas.split(","))))
    parts = chunks("ARTUR-dev", 40)
    tasks = [("ARTUR-dev", ids, args.width, args.lm, a, b, not args.merged) for a, b in grid for ids in parts]
    errors, start = dict.fromkeys(grid, 0), time.time()
    for task, part in zip(tasks, pool.imap(decode_merged if args.merged else decode, tasks)):
        errors[task[4:6]] += sum(word_errors(refs[i], best if args.merged else clean(best[0][1])) for i, best in part)
    out = PAPER / f"results/sweep_{Path(args.lm).stem}_width{args.width}{args.tag}.csv"
    with open(out, "w") as f:
        f.write("alpha,beta,dev_wer\n")
        for (a, b), e in sorted(errors.items(), key=lambda kv: kv[1]):
            f.write(f"{a},{b},{100 * e / words:.4f}\n")
    best = min(errors, key=errors.get)
    print(f"{Path(args.lm).name} width {args.width}: best alpha {best[0]} beta {best[1]} dev WER {100 * errors[best] / words:.3f} "
          f"({len(grid)} points, {time.time() - start:.0f} s) -> {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["lists", "sweep"])
    p.add_argument("--name", default="plain")
    p.add_argument("--sets", default="")
    p.add_argument("--widths", default="100")
    p.add_argument("--width", type=int, default=10)
    p.add_argument("--lm")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--beta", type=float, default=0.0)
    p.add_argument("--alphas", default="")
    p.add_argument("--betas", default="")
    p.add_argument("--tag", default="")
    p.add_argument("--merged", action="store_true")
    a = p.parse_args()
    with mp.get_context("fork").Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as workers:
        (lists if a.mode == "lists" else sweep)(a, workers)
