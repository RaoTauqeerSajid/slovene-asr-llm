"""Step 6: current public multilingual ASR models on the same recordings.

The references spell numbers out in words, while these models prefer digits. With --spell, every vocabulary entry that
contains a digit is switched off during decoding, so the model has to write numbers as words, as our references do.

Usage: asr_baselines.py whisper-large-v3|canary-1b-v2|parakeet-tdt-0.6b-v3 --sets ARTUR,... [--spell] [--official] [--limit N]
Writes results/asr/<model>[_spell]/<set>.parquet with columns utt, text.
"""
import argparse
import glob
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PAPER = Path("/paper")
SETS = {
    "ARTUR-dev": "/home_ro/manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo",
    "ARTUR": "/dataset/artur/v1.0/nemo/test.nemo",
    "CV": "/dataset/commonvoice/v18.0/nemo/clean/all.nemo",
    "FLEURS": "/dataset/fleurs/nemo/clean/all.nemo",
    "GVL": "/dataset/GVL/v4.2/nemo/all.nemo",
    "Sofes": "/dataset/Sofes/v1.0/nemo/all.nemo",
    "VoxPopuli": "/dataset/voxpopuli/nemo/clean/all.nemo",
}
DIGIT = re.compile(r"[0-9]")


def nemo_model(name, spell):
    import nemo.collections.asr as nemo_asr

    model = nemo_asr.models.ASRModel.restore_from(glob.glob(str(PAPER / f"models/{name}/*.nemo"))[0], map_location="cuda").eval()
    if spell:
        pieces = [model.tokenizer.ids_to_tokens([i])[0] for i in range(model.tokenizer.vocab_size)]
        # Canary's prompt entries (<|...|>) must stay available.
        ids = [i for i, p in enumerate(pieces) if DIGIT.search(p) and not p.startswith("<")]
        head = model.log_softmax.mlp.layer0 if name.startswith("canary") else model.joint.joint_net[-1]
        with torch.no_grad():
            head.bias[ids] = -1e4
        print(f"{len(ids)} entries with digits switched off, e.g. {[pieces[i] for i in ids[:12]]}", flush=True)
    kwargs = dict(source_lang="sl", target_lang="sl", pnc="no") if name.startswith("canary") else {}

    def run(entries):
        out = model.transcribe([e["audio_filepath"] for e in entries], batch_size=32, num_workers=8, verbose=False, **kwargs)
        out = out[0] if isinstance(out, tuple) else out
        return [o if isinstance(o, str) else o.text for o in out]

    return run


def whisper(name, spell, official=False):
    import soundfile as sf
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    folder = str(PAPER / f"models/{name}")
    processor = AutoProcessor.from_pretrained(folder)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    options = dict(language="sl", task="transcribe", num_beams=1, do_sample=False)
    if official:  # the settings recommended on OpenAI's model card: decode again at a higher temperature when the output looks unreliable
        del options["do_sample"]
        options.update(condition_on_prev_tokens=False, compression_ratio_threshold=1.35, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                       logprob_threshold=-1.0, no_speech_threshold=0.6, return_timestamps=True)
        torch.manual_seed(0)
    if spell:
        vocab = processor.tokenizer.get_vocab()
        ids = [i for t, i in vocab.items() if DIGIT.search(t) and not t.startswith("<|")]
        options["suppress_tokens"] = sorted(set(model.generation_config.suppress_tokens or []) | set(ids))
        print(f"{len(ids)} entries with digits switched off", flush=True)

    def load(batch):
        audio = [sf.read(e["audio_filepath"], dtype="float32")[0] for e in batch]
        return audio

    @torch.inference_mode()
    def run(entries):
        out = [None] * len(entries)
        order = sorted(range(len(entries)), key=lambda i: entries[i]["duration"])
        short = [i for i in order if entries[i]["duration"] <= 30]
        long = [i for i in order if entries[i]["duration"] > 30]
        groups = [short[i : i + 24] for i in range(0, len(short), 24)]  # fits a 24 GB GPU
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(6) as pool:
            pending = []
            for g in groups:
                pending.append((g, pool.submit(load, [entries[i] for i in g])))
                if len(pending) < 6:
                    continue
                step(pending.pop(0), out)
            for item in pending:
                step(item, out)
        for i in long:  # Whisper's own long-form decoding
            x = processor(load([entries[i]]), sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest",
                          return_attention_mask=True).to("cuda", torch.float16)
            ids = model.generate(**x, **{**options, "return_timestamps": True})
            out[i] = processor.batch_decode(ids, skip_special_tokens=True)[0]
        return out

    def step(item, out):
        group, future = item
        x = processor(future.result(), sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to("cuda", torch.float16)
        ids = model.generate(**x, max_new_tokens=400, **options).long()  # with the fallback, an empty answer turns the batch into decimals
        for i, t in zip(group, processor.batch_decode(ids, skip_special_tokens=True)):
            out[i] = t

    return run


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--sets", default=",".join(k for k in SETS if k != "ARTUR-dev"))
    p.add_argument("--spell", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--official", action="store_true", help="Whisper only: the decoding settings of its model card")
    a = p.parse_args()
    from scoring import clean, word_errors

    run = whisper(a.model, a.spell, a.official) if a.model.startswith("whisper") else nemo_model(a.model, a.spell)
    folder = PAPER / "results/asr" / (a.model + ("_spell" if a.spell else "") + ("_official" if a.official else "") + (f"_first{a.limit}" if a.limit else ""))
    folder.mkdir(parents=True, exist_ok=True)
    for name in a.sets.split(","):
        if (folder / f"{name}.parquet").exists():
            continue
        entries = [json.loads(line) for line in open(SETS[name], encoding="utf-8")][: a.limit]
        start = time.time()
        texts = run(entries)
        seconds = time.time() - start
        pd.DataFrame({"utt": range(len(texts)), "text": texts}).to_parquet(folder / f"{name}.parquet", index=False)
        refs = [clean(e["text"]) for e in entries]
        errors = sum(word_errors(r, clean(t)) for r, t in zip(refs, texts))
        digits = sum(bool(DIGIT.search(t)) for t in texts)
        hours = sum(e["duration"] for e in entries) / 3600
        print(f"{folder.name} {name}: WER {100 * errors / sum(len(r.split()) for r in refs):.2f}, {digits} outputs with digits, "
              f"{hours:.2f} h audio in {seconds:.0f} s on {torch.cuda.get_device_name()}", flush=True)
