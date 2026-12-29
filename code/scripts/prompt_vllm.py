"""Prompting and hypotheses-to-transcript mapping on the cleaned lists, with deterministic decoding.

The prompts are built by the thesis's own classes, unchanged. What differs from the thesis runs:
  * temperature 0. The thesis used each model's default settings, and Gemma 3, Llama 3.1 and EuroLLM sample at random by
    default, so the same input could get different answers.
  * event symbols are removed from the hypotheses before the model reads them.

Usage: prompt_vllm.py <model> <method>[,<method>...] --sets ARTUR-dev[,ARTUR,...] --n 5,10 [--out folder]
Methods: zero-shot-gec, one-shot-gec, task-activating-gec, selection, h2t; the first four also in English (+en) and with the probabilities of the
         hypotheses (+scores, +en+scores), see prompt_texts.py
Writes <out>/<model>/<method>_n<N>_<set>.parquet with columns utt, answer (raw text of the answer), tokens and finish ("length": cut at 256 tokens; both
only in files written since the third round of reviews).
--lists words: the lists of the word 4-gram fusion; the probabilities in the prompts then come from the score of the fusion.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home_ro/slollmasr")
PAPER = Path("/paper")
# On H100 nodes vLLM would pick flash attention 3, which lacks the "tanh softcapping" of Gemma 2 models (GaMS-9B is one of them).
os.environ.setdefault("VLLM_FLASH_ATTN_VERSION", "2")


def prompt_builder(method):
    """A function of (hypotheses, first-pass scores)."""
    if "+" in method:
        from prompt_texts import build

        return lambda h, s: build(method, h, s)
    if method == "h2t":
        from data.build_h2t_prompt import build_h2t_prompt

        return lambda h, s: build_h2t_prompt(h)
    from prompting.gec.one_shot.one_shot_gec import OneShotGec
    from prompting.gec.task_activating.task_activating_gec import TaskActivatingGec
    from prompting.gec.zero_shot.zero_shot_gec import ZeroShotGec
    from prompting.selection.zero_shot.zero_shot_selection import ZeroShotSelection

    cls = {
        "zero-shot-gec": ZeroShotGec,
        "one-shot-gec": OneShotGec,
        "task-activating-gec": TaskActivatingGec,
        "selection": ZeroShotSelection,
    }[method]
    build = object.__new__(cls)._build_chat  # only the prompt text is needed, not the class's own model loading
    return lambda h, s: build(h)


def main(a):
    from transformers import AutoConfig

    # Gemma 2 models (GaMS-9B is one of them) limit the attention scores (attn_logit_softcapping). On B200 and B300 GPUs, vLLM would use the kernels of
    # TensorRT-LLM, to which it does not pass this limit, without a warning; the answers of Gemma 2 27B then become useless.
    config = AutoConfig.from_pretrained(a.model)
    capped = getattr(config, "attn_logit_softcapping", None) is not None
    if capped:
        os.environ["VLLM_USE_TRTLLM_ATTENTION"] = "0"
    print(f"{a.model}: {type(config).__name__}, limit of the attention scores: {capped}", flush=True)
    from vllm import LLM, SamplingParams

    lists = pd.read_parquet(PAPER / f"lists/{a.lists}_clean.parquet", columns=["set", "utt", "rank", "text_id", "score"])
    lists = lists[lists["set"].isin(a.sets.split(",")) & (lists["rank"] < max(map(int, a.n.split(","))))]
    texts = pd.read_parquet(PAPER / "work/texts.parquet").text
    lists["text"] = texts.iloc[lists.text_id].to_numpy()

    llm = LLM(a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.88, enable_prefix_caching=True, block_size=32,
              seed=0, limit_mm_per_prompt={"image": 0} if "gemma-3" in a.model else None)
    tokenizer = llm.get_tokenizer()
    greedy = SamplingParams(temperature=0.0, max_tokens=256)
    folder = Path(a.out) / a.model.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    for method in a.methods.split(","):
        build = prompt_builder(method)
        for n in map(int, a.n.split(",")):
            for corpus in a.sets.split(","):
                target = folder / f"{method}_n{n}_{corpus}.parquet"
                if target.exists():
                    continue
                part = lists[(lists["set"] == corpus) & (lists["rank"] < n)].sort_values(["utt", "rank"])
                grouped = part.groupby("utt")[["text", "score"]].agg(list)
                prompts = [build(h, s) for h, s in zip(grouped.text, grouped.score)]
                if not isinstance(prompts[0], str):
                    prompts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
                # The chat template already contains the start token; plain prompts get it from the tokenizer.
                chat = method != "h2t"
                ids = [tokenizer(p, add_special_tokens=not chat)["input_ids"] for p in prompts]
                start = time.time()
                answers = llm.generate([{"prompt_token_ids": i} for i in ids], greedy, use_tqdm=False)
                pd.DataFrame({"utt": grouped.index, "answer": [x.outputs[0].text for x in answers], "tokens": [len(x.outputs[0].token_ids) for x in answers], "finish": [x.outputs[0].finish_reason for x in answers]}).to_parquet(target, index=False)
                cut = sum(x.outputs[0].finish_reason == "length" for x in answers)
                seconds = time.time() - start
                print(f"{a.model} {method} n={n} {corpus}: {len(ids)} prompts, {sum(map(len, ids)) / len(ids):.0f} tokens each, "
                      f"{seconds:.0f} s, {cut} answers cut at 256 tokens", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("methods")
    p.add_argument("--sets", default="ARTUR-dev")
    p.add_argument("--n", default="5,10")
    p.add_argument("--lists", default="plain")
    p.add_argument("--out", default="/paper/results/prompting")
    main(p.parse_args())
