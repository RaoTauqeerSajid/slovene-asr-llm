"""Pseudo-log-likelihood of every unique text under SloBERTa, defined as in the thesis (fast_masked_rescorer.py):
mask one token at a time and sum the log-probabilities of the true tokens. Batched by length, all scores kept.
The model runs in 32-bit: in 16-bit, 0.3 % of the texts got scores that were wrong by 1 to 19 (work/control_sloberta.py).

Usage: masked_score.py <model> <texts.parquet> <out.npy>
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

BUDGET = 65536  # tokens per batch


@torch.inference_mode()
def main(name, texts_file, out):
    texts = pd.read_parquet(texts_file, columns=["text"]).text.tolist()
    known = np.load(out) if Path(out).exists() else np.empty(0)  # saved after every block, so a job can continue
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    while len(known) < len(texts):
        known = np.concatenate([known, score(model, tokenizer, texts[len(known) : len(known) + 1_000_000])])
        np.save(out + ".part.npy", known)
        os.replace(out + ".part.npy", out)
        print(f"{len(known)}/{len(texts)} texts saved to {out}", flush=True)


def score(model, tokenizer, texts):
    ids = []
    for i in range(0, len(texts), 100_000):
        ids += tokenizer(texts[i : i + 100_000], return_attention_mask=False)["input_ids"]  # adds <s> ... </s>
    lengths = np.array([len(x) for x in ids])
    print(f"{len(ids)} texts, {(lengths * (lengths - 2)).sum()} masked tokens to read, {torch.cuda.get_device_name()}", flush=True)
    scores = np.zeros(len(ids))
    order = np.argsort(-lengths, kind="stable")
    at, start, shown = 0, time.time(), 0
    while at < len(order):
        length = int(lengths[order[at]])
        inner = length - 2
        if inner <= 0:  # empty text
            break
        n = max(1, BUDGET // (length * inner))
        batch = [i for i in order[at : at + n] if lengths[i] == length]  # equal lengths only: no padding needed
        x = torch.tensor([ids[i] for i in batch], device="cuda")
        copies = x[:, None].expand(-1, inner, -1).clone()  # one copy per masked position
        position = torch.arange(1, length - 1, device="cuda")
        copies[:, torch.arange(inner, device="cuda"), position] = tokenizer.mask_token_id
        total = torch.zeros(len(batch), dtype=torch.float64, device="cuda")
        flat, target = copies.reshape(-1, length), x[:, 1:-1].reshape(-1)
        row = torch.arange(len(batch), device="cuda").repeat_interleave(inner)
        where = position.repeat(len(batch))
        step = max(1, BUDGET // length)
        for s in range(0, len(flat), step):
            piece = slice(s, s + step)
            hidden = model.roberta(flat[piece]).last_hidden_state if hasattr(model, "roberta") else model.base_model(flat[piece]).last_hidden_state
            hidden = hidden[torch.arange(hidden.shape[0], device="cuda"), where[piece]]
            logits = model.lm_head(hidden).float()
            total.index_add_(0, row[piece], torch.log_softmax(logits, -1).gather(1, target[piece, None])[:, 0].double())
        scores[batch] = total.cpu().numpy()
        at += len(batch)
        if time.time() - shown > 60:
            shown = time.time()
            print(f"  {at}/{len(order)} texts", flush=True)
    assert np.isfinite(scores).all()
    print(f"done in {time.time() - start:.0f} s", flush=True)
    return scores


if __name__ == "__main__":
    main(*sys.argv[1:4])
