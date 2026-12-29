"""Speed of the prompted and fine-tuned LLMs, same sample and same two measurements as speed.py.
The timed part ends with the clean transcript; it includes the search for the closest hypothesis (selection) or the rule for broken answers (all other
methods). The lists are those of the timed search of the same job (speed.emitted). vLLM forms the batches itself: at most 256 requests and 16,384 tokens in
one step, with the instruction kept in its cache.
Usage: speed_vllm.py <model> <method>[,<method>] --out <folder> [--limit N] [--words]       (N = 10 hypotheses; --words: the lists of the timed word 4-gram fusion)"""
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

from prompt_vllm import prompt_builder
from scoring import clean_prompted, map_selection, unbroken
from speed import emitted

PAPER = Path("/paper")
if __name__ == "__main__":
    model, methods = sys.argv[1], sys.argv[2].split(",")
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
    folder = PAPER / "results" / sys.argv[sys.argv.index("--out") + 1]
    folder.mkdir(parents=True, exist_ok=True)
    short, tail = model.split("/")[-1], "_words" if "--words" in sys.argv else ""
    methods = [m for m in methods if not (folder / f"{short}_{m}{tail}.json").exists()]
    if not methods:
        sys.exit()
    import torch
    from vllm import LLM, SamplingParams

    sample = json.load(open(PAPER / "work/speed_sample.json"))
    sample = emitted([s for i, s in enumerate(sample) if i % 200 < limit] if limit else sample, folder)
    if tail:
        sample = [s | dict(texts=s["texts_words"], first_pass=s["score_words"]) for s in sample]
    llm = LLM(model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, enable_prefix_caching=True, block_size=32, seed=0,
              limit_mm_per_prompt={"image": 0} if "gemma-3" in model else None)
    tokenizer, greedy = llm.get_tokenizer(), SamplingParams(temperature=0.0, max_tokens=256)
    for method in methods:
        build = prompt_builder(method)

        def run(items):
            prompts = [build(s["texts"][:10], s["first_pass"][:10]) for s in items]
            if not isinstance(prompts[0], str):
                prompts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
            ids = [tokenizer(p, add_special_tokens=method == "h2t")["input_ids"] for p in prompts]
            answers = [x.outputs[0].text for x in llm.generate([{"prompt_token_ids": i} for i in ids], greedy, use_tqdm=False)]
            return [map_selection(a, s["texts"][:10]) if method.split("+")[0] == "selection" else unbroken(clean_prompted(a), s["texts"][:10]) for a, s in zip(answers, items)]

        batch, single = [], []
        run(sample[:8])
        for _ in range(3):
            llm.reset_prefix_cache()  # otherwise a repeated prompt would be free
            start = time.perf_counter()
            answers = run(sample)
            batch.append(time.perf_counter() - start)
        llm.reset_prefix_cache()
        run([s for s in sample if not s["single"]][:1] or sample[:1])  # the instruction may stay in the cache, as in real use
        for s in sample:
            if s["single"]:
                start = time.perf_counter()
                run([s])
                single.append(time.perf_counter() - start)
        json.dump(dict(gpu=torch.cuda.get_device_name(), node=socket.gethostname(), batch=batch, single=single, output=answers), open(folder / f"{short}_{method}{tail}.json", "w"), ensure_ascii=False)
        print(f"{short} {method}{tail}: batch {np.round(batch, 2).tolist()} s, single median {np.median(single):.3f} s", flush=True)
