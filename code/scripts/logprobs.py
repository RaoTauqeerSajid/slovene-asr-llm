"""CTC log-probabilities in 32-bit precision, so no utterance overflows. One .npy of stacked frames per corpus plus offsets."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import nemo.collections.asr as nemo_asr

OUT = Path("/paper/logprobs")
SETS = {
    "ARTUR-dev": "/home_ro/manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo",
    "ARTUR": "/dataset/artur/v1.0/nemo/test.nemo",
    "CV": "/dataset/commonvoice/v18.0/nemo/clean/all.nemo",
    "FLEURS": "/dataset/fleurs/nemo/clean/all.nemo",
    "GVL": "/dataset/GVL/v4.2/nemo/all.nemo",
    "Sofes": "/dataset/Sofes/v1.0/nemo/all.nemo",
    "VoxPopuli": "/dataset/voxpopuli/nemo/clean/all.nemo",
}


class Audio(torch.utils.data.Dataset):
    def __init__(self, entries):
        self.entries = entries

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, i):
        audio, rate = sf.read(self.entries[i]["audio_filepath"], dtype="float32")
        assert rate == 16000 and audio.ndim == 1, self.entries[i]["audio_filepath"]
        return i, torch.from_numpy(audio)


def collate(batch):
    ids, audio = zip(*batch)
    lengths = torch.tensor([len(a) for a in audio])
    return ids, torch.nn.utils.rnn.pad_sequence(audio, batch_first=True), lengths


def batches(entries, max_seconds=400, max_items=64):
    order = sorted(range(len(entries)), key=lambda i: entries[i]["duration"])
    batch, longest = [], 0.0
    for i in order:
        longest = max(longest, entries[i]["duration"])
        if batch and (longest * (len(batch) + 1) > max_seconds or len(batch) == max_items):
            yield batch
            batch, longest = [], entries[i]["duration"]
        batch.append(i)
    if batch:
        yield batch


@torch.inference_mode()
def main(names):
    model = nemo_asr.models.ASRModel.restore_from("/home_ro/models/asr/conformer_ctc_bpe.nemo", map_location="cuda").eval().float()
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    for name in names:
        entries = [json.loads(line) for line in open(SETS[name], encoding="utf-8")]
        loader = torch.utils.data.DataLoader(Audio(entries), batch_sampler=list(batches(entries)), collate_fn=collate, num_workers=12)
        start, parts = time.time(), [None] * len(entries)
        for ids, audio, lengths in loader:
            log_probs, out_len, _ = model(input_signal=audio.cuda(non_blocking=True), input_signal_length=lengths.cuda())
            log_probs = log_probs.float().cpu().numpy()
            for row, i in enumerate(ids):
                parts[i] = log_probs[row, : int(out_len[row])]
        assert all(np.isfinite(p).all() for p in parts), f"non-finite values in {name}"
        offsets = np.cumsum([0] + [len(p) for p in parts])
        np.save(OUT / f"{name}.npy", np.concatenate(parts))
        np.save(OUT / f"{name}.offsets.npy", offsets)
        hours = sum(e["duration"] for e in entries) / 3600
        print(f"{name}: {len(entries)} utterances, {hours:.2f} h, {offsets[-1]} frames, {time.time() - start:.0f} s, all finite", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(SETS))
