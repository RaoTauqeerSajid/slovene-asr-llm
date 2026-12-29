"""Log-likelihood of every unique text under a causal LLM.

Same definition as the thesis (rescoring/causal/causal_rescorer.py): the sum of token log-probabilities of
BOS + text + EOS, with the thesis's own tokenizer class. Two differences, neither of which changes the definition:
  * log_softmax runs in 32-bit. The thesis ran it in bfloat16, which rounds each token's log-probability.
  * texts are batched by length and every score is kept, so later steps need no GPU.

Usage: llm_score.py <llm> <tokenizer> <texts.parquet> <out.npy> [--bf16-logsoftmax] [--budget TOKENS] [--start N]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from score_blocks import part_file, run

sys.path.insert(0, "/home_ro/slollmasr")
from rescoring.causal.custom_tokenizer import CustomTokenizer  # noqa: E402


def encode(tokenizer, texts):
    fast = tokenizer.tokenizer
    ids = []
    for i in range(0, len(texts), 100_000):
        ids += fast(texts[i : i + 100_000], add_special_tokens=False, return_attention_mask=False)["input_ids"]
    bos = [] if tokenizer.bos_id is None else [tokenizer.bos_id]
    eos = [] if tokenizer.eos_id is None else [tokenizer.eos_id]
    ids = [bos + x + eos for x in ids]
    for i in np.random.default_rng(0).choice(len(texts), min(2000, len(texts)), replace=False):
        assert ids[i] == tokenizer.text_to_ids(texts[i]), ("batched tokenisation differs", texts[i])
    return ids


@torch.inference_mode()
def main(a):
    texts = pd.read_parquet(a.texts, columns=["text"]).text.tolist()[: a.stop]
    # The text table only ever grows, so existing scores stay valid. Results are saved after every block, so a job that
    # runs out of time continues where it stopped.
    target = part_file(a.out, a.start) if a.start else Path(a.out)
    if target.exists() and a.start + len(np.load(target, mmap_mode="r")) == len(texts):
        print(f"{target} is complete")
        return
    tokenizer = CustomTokenizer(a.tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        a.llm, is_decoder=True, attn_implementation="flash_attention_2", dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    run(texts, a.out, a.start, a.block, lambda block: score(a, model, tokenizer, block))


def score(a, model, tokenizer, texts):
    ids = encode(tokenizer, texts)
    lengths = np.array([len(x) for x in ids])
    decoder, head = model.get_decoder(), model.get_output_embeddings()
    text_config = model.config.get_text_config()
    cap = getattr(text_config, "final_logit_softcapping", None)
    print(f"{a.llm}: {len(texts)} texts, {lengths.sum()} tokens, longest {lengths.max()}, logit cap {cap}, "
          f"{torch.cuda.get_device_name()}, {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)

    scores = np.full(len(texts), np.nan, dtype=np.float64)
    order = np.argsort(-lengths, kind="stable")  # longest first: a memory problem shows up at once
    start, done, at, shown = time.time(), 0, 0, 0
    while at < len(order):
        n = max(1, min(a.max_batch, a.budget // int(lengths[order[at]])))
        batch = order[at : at + n]
        width = int(lengths[batch[0]])
        inside = np.arange(width) < lengths[batch][:, None]
        padded = np.full((len(batch), width), tokenizer.pad_id, dtype=np.int64)
        padded[inside] = np.concatenate([ids[i] for i in batch])
        input_ids, mask = torch.from_numpy(padded), torch.from_numpy(inside.astype(np.int64))
        input_ids, mask = input_ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)
        hidden = decoder(input_ids=input_ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
        keep = mask[:, 1:].bool()
        hidden, targets = hidden[keep], input_ids[:, 1:][keep]
        parts = []
        for h, t in zip(hidden.split(a.head_chunk), targets.split(a.head_chunk)):
            logits = head(h)
            if cap is not None:
                logits = torch.tanh(logits / cap) * cap
            if not a.bf16_logsoftmax:
                logits = logits.float()
            parts.append(torch.log_softmax(logits, dim=-1).gather(1, t[:, None])[:, 0].double())
        rows = torch.arange(len(batch), device="cuda")[:, None].expand(-1, width - 1)[keep]
        total = torch.zeros(len(batch), dtype=torch.float64, device="cuda").index_add_(0, rows, torch.cat(parts))
        scores[batch] = total.cpu().numpy()
        at += len(batch)
        done += int(lengths[batch].sum())
        if time.time() - shown > 60:
            shown = time.time()
            print(f"  {at}/{len(order)} texts, {done / (time.time() - start):.0f} tokens/s", flush=True)
    assert np.isfinite(scores).all()
    print(f"done in {time.time() - start:.0f} s, {done / (time.time() - start):.0f} tokens/s", flush=True)
    return scores


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("llm")
    p.add_argument("tokenizer")
    p.add_argument("texts")
    p.add_argument("out")
    p.add_argument("--bf16-logsoftmax", action="store_true")
    p.add_argument("--budget", type=int, default=32768)
    p.add_argument("--max-batch", type=int, default=2048)
    p.add_argument("--block", type=int, default=1_000_000)
    p.add_argument("--start", type=int, default=0, help="score only the texts from here on, into a separate part file (score_blocks.py)")
    p.add_argument("--stop", type=int, help="score only the texts before this one, so that several short jobs can share a model (join_parts.py puts the parts together)")
    p.add_argument("--head-chunk", type=int, default=8192)
    main(p.parse_args())
