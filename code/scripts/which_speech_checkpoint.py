"""Which training run gave the two early speech models? Compares trained tensors of the published models with the stored checkpoints.
Usage: which_speech_checkpoint.py        run anywhere; reads only"""
import glob
import json
import struct
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
RUNS = {"conformer-ctc-sloveniangpt": "exp/training/speechlm2/SlovenianGPT/*/logs/checkpoints/*.ckpt", "conformer-ctc-gams-9b": "exp-old/speechlm2/cjvt_GaMS-9B/*/logs/checkpoints/*.ckpt"}


def published(file, names):
    with open(file, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        head = json.loads(h.read(n))
        for k in names(head):
            e = head[k]
            h.seek(8 + n + e["data_offsets"][0])
            yield k, torch.frombuffer(bytearray(h.read(e["data_offsets"][1] - e["data_offsets"][0])), dtype={"BF16": torch.bfloat16, "F32": torch.float32}[e["dtype"]]).reshape(e["shape"]).float()


pick = lambda head: [k for k in head if "layers.10.self_attn.q_proj.lora_B" in k or "layers.10.self_attn.v_proj.lora_A" in k or "modality_adapter.layers.1.feed_forward1.linear1.weight" in k]  # noqa: E731
for model, pattern in RUNS.items():
    file = glob.glob(str(ROOT / f".cache/huggingface/hub/models--aklemen--{model}/snapshots/*/model.safetensors"))[0]
    own = dict(published(file, pick))
    print(model, list(own))
    for c in sorted(glob.glob(str(ROOT / pattern))):
        state = torch.load(c, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
        print("   ", *[f"{float((state[k].float() - v).norm() / v.norm()):.4f}" for k, v in own.items()], c.split("/")[-4], c.split("/")[-1])
