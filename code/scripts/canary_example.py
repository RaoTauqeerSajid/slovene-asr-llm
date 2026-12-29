"""Settings of the beam search of the second recogniser, and one utterance with the log-probability of every token, which shows what the score in our lists means.
Usage: canary_example.py <set> <utterance>        writes results/canary_settings.json (needs a GPU and the environment of canary_nbest.py)"""
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from asr_baselines import SETS
from canary_nbest import load

PAPER = Path("/paper")

if __name__ == "__main__":
    corpus, utt = sys.argv[1], int(sys.argv[2])
    entries = [json.loads(line) for line in open(SETS[corpus], encoding="utf-8")]
    entry = entries[utt]
    model = load(40, 0.0)
    seen, decode = {}, model.decoding.decode_predictions_tensor

    def spy(*args, **kwargs):  # what the search receives: output of the encoder and the tokens of the prompt
        import inspect

        seen.update(inspect.signature(decode).bind(*args, **kwargs).arguments)
        return decode(*args, **kwargs)

    model.decoding.decode_predictions_tensor = spy
    out = model.transcribe([entry["audio_filepath"], *(e["audio_filepath"] for e in entries[20:23])], batch_size=16, num_workers=8, verbose=False, return_hypotheses=True, source_lang="sl", target_lang="sl", pnc="no")
    out = out[0] if isinstance(out, tuple) else out
    x = out[0]
    best = getattr(x, "n_best_hypotheses", x if isinstance(x, list) else [x])[:3]
    settings = OmegaConf.to_container(model.cfg.decoding, resolve=True)
    prompts, states, mask = seen["decoder_input_ids"], seen["encoder_hidden_states"], seen["encoder_input_mask"]
    end, pad = model.tokenizer.eos_id, model.tokenizer.pad_id
    result, found = [], None
    print("training mode after transcribe():", model.transf_decoder.training)
    model.eval()  # transcribe() can leave the model in training mode, and dropout would then change the values
    for row in range(len(prompts)):  # the order inside the batch can differ from the order of the files
        prompt = [int(i) for i in prompts[row] if int(i) != pad]
        values = []
        for h in best:
            ids = [int(i) for i in h.y_sequence]
            ids = ids[len(prompt) :] if ids[: len(prompt)] == prompt else ids
            ids = ids if ids and ids[-1] == end else [*ids, end]
            whole = torch.tensor([prompt + ids], device="cuda")
            with torch.inference_mode():
                hidden = model.transf_decoder(input_ids=whole[:, :-1], decoder_mask=torch.ones_like(whole[:, :-1]), encoder_embeddings=states[row : row + 1], encoder_mask=mask[row : row + 1])
                p = model.log_softmax(hidden_states=hidden)
            value = p[0, len(prompt) - 1 :].float().gather(1, torch.tensor(ids, device="cuda")[:, None])[:, 0].tolist()
            values.append(dict(text=h.text, score=float(h.score), sum_of_tokens=sum(value), tokens=[[t, round(v, 4)] for t, v in zip(model.tokenizer.ids_to_tokens(ids), value)]))
        print(row, model.tokenizer.ids_to_tokens(prompt), [(round(v["score"], 3), round(v["sum_of_tokens"], 3)) for v in values])
        if found is None or sum(v["sum_of_tokens"] for v in values) > found[0]:
            found = sum(v["sum_of_tokens"] for v in values), values, model.tokenizer.ids_to_tokens(prompt)
    _, result, prompt = found
    assert all(abs(v["score"] - v["sum_of_tokens"]) < 0.02 for v in result), "the score is not the sum of the tokens"
    json.dump(dict(model="nvidia/canary-1b-v2", beam_size=40, length_penalty=0.0, source_lang="sl", target_lang="sl", pnc="no", prompt=prompt, decoding=settings, example=dict(set=corpus, utt=utt, audio=Path(entry["audio_filepath"]).name, hypotheses=result)), open(PAPER / "results/canary_settings.json", "w"), indent=1, ensure_ascii=False, default=str)
