"""Utterances, hours and words of the training and the validation part of the mapping models (h2t_finetune.py: train_test_split(test_size=0.05, shuffle=True, seed=42)).
The order of the published examples is found by comparing their transcripts with the manifests of the training data. Writes results/tables/mapping_split.csv"""
import glob, json, math, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from make_lists import DATA
B = "../"
read = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
whisper = read(B + "beams/whisper/artur/train/whisper_manifest_cleaned.nemo")
used = {x["recording"]["sources"][0]["source"] for x in read(B + "custom-datasets/artur/clean/lhotse-with-nemo-script/train.jsonl")}
full = [x for x in read(DATA / "artur/v1.0/nemo/train.nemo") if x["audio_filepath"] in used]
rows = []
for name, mixed in (("ctc-h2t", False), ("whisper-ctc-h2t", True)):
    f = glob.glob(B + f".cache/huggingface/hub/datasets--aklemen--{name}/snapshots/*/data/*.parquet")[0]
    done = [c[0]["content"] for c in pd.read_parquet(f, columns=["completion"]).completion]
    for label, order in (("manifest order", full), ("whisper order", whisper)):
        if mixed:
            k = round(0.7 * len(done)); first = whisper[:k]; seen = {x["utterance"] for x in first}
            o = first + [x for x in order if x["utterance"] not in seen]
        else: o = order
        same = len(o) == len(done) and np.mean([a["text"] == b for a, b in zip(o, done)])
        print(name, label, len(done), len(o), "same transcripts:", same, flush=True)
        if same > 0.9999 and same < 1: print("   different:", [(a["text"][:60], b[:60]) for a, b in zip(o, done) if a["text"] != b][:6])
        if same > 0.9999 and label == "manifest order":
            n = len(done); t = math.ceil(0.05 * n); p = np.random.default_rng(42).permutation(n)
            sec, words = np.array([x["duration"] for x in o]), np.array([len(x["text"].split()) for x in o])
            for part, i in (("training", p[t:]), ("validation", p[:t]), ("all", p)):
                rows.append(dict(data=name, order=label, part=part, utterances=len(i), hours=sec[i].sum() / 3600, words=int(words[i].sum())))
t = pd.DataFrame(rows); print(t.round(3).to_string(index=False)); t.to_csv("results/tables/mapping_split.csv", index=False)
