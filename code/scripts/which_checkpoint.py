"""Which training run gave each published mapping model? Compares "published model minus base model" with the low-rank update of every stored adapter
in two layers. Usage: which_checkpoint.py [part of the model name]        run in the folder above csl-paper"""
import glob
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / ".cache/huggingface/hub"
RUNS = ["exp/training/h2t/*/*/results", "exp-old/lora-fine-tune/*/*/results"]
MODELS = {"gams-9b-ctc-h2t-128-64": "cjvt--GaMS-9B", "gams-9b-whisper-ctc-h2t": "cjvt--GaMS-9B", "sloveniangpt-ctc-h2t-128-64": "aklemen--SlovenianGPT", "sloveniangpt-whisper-ctc-h2t-128-64": "aklemen--SlovenianGPT"}


def tensor(file, key):
    with open(file, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        e = json.loads(h.read(n))[key]
        h.seek(8 + n + e["data_offsets"][0])
        raw = h.read(e["data_offsets"][1] - e["data_offsets"][0])
    x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32) if e["dtype"] == "BF16" else np.frombuffer(raw, {"F32": np.float32, "F16": np.float16}[e["dtype"]]).astype(np.float32)
    return x.reshape(e["shape"])


def weight(model, key):
    index = next(HUB.glob(f"models--{model}/snapshots/*/model.safetensors.index.json"))
    return tensor(index.parent / json.load(open(index))["weight_map"][key], key)


for model, base in MODELS.items():
    if len(sys.argv) > 1 and sys.argv[1] != model:
        continue
    for layer in ("model.layers.10.self_attn.q_proj", "model.layers.25.mlp.down_proj"):
        change, rows = weight(f"aklemen--{model}", layer + ".weight") - weight(base, layer + ".weight"), []
        for f in [f for r in RUNS for f in glob.glob(str(ROOT / r / "*/adapter_config.json"))]:
            c = json.load(open(f))
            if ("GaMS" in c["base_model_name_or_path"]) != ("GaMS" in base) or c["r"] != 128 or "checkpoint" in f and Path(f).parents[1].joinpath("adapter").exists():  # the published models have rank 128; the final adapter is the kept checkpoint
                continue
            a = f.replace("config.json", "model.safetensors")
            x = tensor(a, f"base_model.model.{layer}.lora_B.weight") @ tensor(a, f"base_model.model.{layer}.lora_A.weight") * (c["lora_alpha"] / (c["r"] ** 0.5 if c.get("use_rslora") else c["r"]))
            rows.append((np.linalg.norm(x - change) / np.linalg.norm(change), c["r"], str(Path(f).parent.relative_to(ROOT))))
        print(model, layer, "| best two:", *[f"{d:.3f} (rank {r}) {n}" for d, r, n in sorted(rows)[:3]], sep="\n    ")
