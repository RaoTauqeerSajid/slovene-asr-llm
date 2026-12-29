"""Speed of every stage on one GPU, on the sample of speed_sample.py. All stages run one after the other in one job.

Each stage is timed twice:
  batch    all 1,200 utterances with the batch sizes of the experiments; three runs -> RTFx
  single   600 utterances one by one, seconds for each -> delay after the end of the utterance
Reading files and loading models is not timed; the choice of the final transcript is. Each stage writes <out>/<stage>.json and is skipped if the
file exists. The decoder skips weak prefixes early only if a language model is attached ("early stop"). The search without a language model
therefore gets a scorer with both weights at 0, which switches the early stop on and adds nothing to the scores.

Further stages of the second round:
  fusion=<n-gram model or ->   search with the word 4-gram model (tools/word_beam), and with the same program without a model
  tree=<short>=<model>=<tokenizer>   rescoring in which the shared beginnings of the hypotheses are calculated once (tree_model.py)
  chain=<short>=<model>=<tokenizer>[=fusion]  recogniser, search and rescoring one after the other, utterance by utterance, from the sound to the final
                               text; the search is tools/word_beam, without a model or (fusion) with the word 4-gram model
Third round: the timed search ends with the merged and sorted list, as make_lists.py writes it, and the LLMs get the lists that the timed search of the
same job has produced (emitted()). Every result also holds the largest GPU memory of the stage; the counter is set back before each stage.

Usage: speed.py recogniser | beam | words=<n-gram model> | salm=<variant> | mlm=<model> | llm=<short>=<model>=<tokenizer> | ...  --out <folder> [--limit N for a test]
"""
import json
import multiprocessing as mp
import os
import pickle
import socket
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PAPER = Path("/paper")
CORES = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))


def load_sample(limit):
    sample = json.load(open(PAPER / "work/speed_sample.json"))
    return [s for i, s in enumerate(sample) if i % 200 < limit] if limit else sample


def save(name, folder, **values):
    import torch

    info = dict(gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else "none", node=socket.gethostname(), cores=CORES)
    if torch.cuda.is_available() and not name.startswith(("greedy", "beam", "Words")):  # these stages do not use the GPU
        info["gpu_memory_gb"] = torch.cuda.max_memory_allocated() / 1e9
        torch.cuda.reset_peak_memory_stats()
    folder.mkdir(parents=True, exist_ok=True)
    json.dump(info | values, open(folder / f"{name}.json", "w"), ensure_ascii=False)
    print(f"{name}: batch {np.round(values['batch'], 2).tolist()} s, single median {np.median(values['single']):.3f} s, 95th percentile {np.percentile(values['single'], 95):.3f} s", flush=True)


def word_beam(folder, name, *more, output, threads=CORES):
    """Command line of tools/word_beam for the saved frames of the sample, without a model ("-") or with a word 4-gram model."""
    w = json.load(open(PAPER / "results/fusion/words.json")) if name != "-" else dict(alpha=0, beta=0)
    model = str(PAPER / f"models/words_{name}.binary") if name != "-" else "-"
    return [str(PAPER / "tools/word_beam"), str(PAPER / "work/pieces.txt"), str(folder / "frames.npy"), str(folder / "offsets64.npy"), model, "100", str(threads), f"{w['alpha']}:{w['beta']}", output, f"unk={w.get('penalty', 0)}", *more]


def emitted(sample, folder):
    """Puts the lists of the timed searches of this folder into the sample: texts and first-pass scores, for the word 4-gram fusion without the shares of
    the model and of the length, and the score of the model. Nothing changes if the searches have not been timed yet."""
    for stage, tail, name in (("beam_program_without_model", "", "-"), ("beam_words", "_words", "full")):
        if not (folder / f"{stage}.tsv").exists():
            continue
        w = json.load(open(PAPER / "results/fusion/words.json")) if name != "-" else dict(alpha=0, beta=0)
        lists = {}
        for line in open(folder / f"{stage}.tsv", encoding="utf-8"):
            u, score, lm, chars, text = line.rstrip("\n").split("\t")
            score, x = float(score), lists.setdefault(int(u), {})
            x[text] = (np.logaddexp(x[text][0], score) if text in x else score, float(lm), int(chars))
        for i, s in enumerate(sample):
            order = sorted(lists[i].items(), key=lambda t: -t[1][0])
            s["paper" + tail] = s["texts" + tail], s["first_pass" + tail], s["text_ids" + tail], s.get("ngram_words")
            s["texts" + tail] = [t for t, _ in order]
            s["first_pass" + tail] = [v[0] - w["alpha"] * v[1] - w["beta"] * v[2] for _, v in order]
            s["score" + tail] = [v[0] for _, v in order]  # score of the search itself; the prompts with probabilities use it (prompt_vllm.py)
            if tail:
                s["ngram_words"] = [v[1] for _, v in order]
    return sample


def clock():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def recogniser(sample, folder):
    import nemo.collections.asr as nemo_asr
    import torch

    from logprobs import Audio, batches, collate

    model = nemo_asr.models.ASRModel.restore_from("/home_ro/models/asr/conformer_ctc_bpe.nemo", map_location="cuda").eval().float()
    model.preprocessor.featurizer.dither, model.preprocessor.featurizer.pad_to = 0.0, 0
    entries = [dict(audio_filepath=s["audio"], duration=s["duration"]) for s in sample]
    audio = [Audio(entries)[i] for i in range(len(entries))]

    @torch.inference_mode()
    def run(ids):
        _, x, n = collate([audio[i] for i in ids])
        y, m, _ = model(input_signal=x.cuda(), input_signal_length=n.cuda())
        y = y.float().cpu().numpy()
        return [y[r, : int(m[r])] for r in range(len(ids))]

    for i in range(20):
        run([i % len(audio)])
    batch, out = [], {}
    for _ in range(3):
        start = clock()
        for ids in batches(entries):
            out.update(zip(ids, run(ids)))
        batch.append(clock() - start)
    single = []
    for i, s in enumerate(sample):
        if s["single"]:
            start = clock()
            run([i])
            single.append(clock() - start)
    np.save(folder / "frames.npy", np.concatenate([out[i] for i in range(len(sample))]))
    np.save(folder / "offsets.npy", np.cumsum([0] + [len(out[i]) for i in range(len(sample))]))
    save("recogniser", folder, batch=batch, single=single)
    greedy_one(out[0])
    batch, single = [], []
    for _ in range(3):
        start = time.perf_counter()
        texts = [greedy_one(out[i]) for i in range(len(sample))]
        batch.append(time.perf_counter() - start)
    for i, s in enumerate(sample):
        if s["single"]:
            start = time.perf_counter()
            greedy_one(out[i])
            single.append(time.perf_counter() - start)
    save("greedy", folder, batch=batch, single=single, output=texts)


def greedy_one(frames):
    """Most probable unit of every frame, repeats and blanks removed: decoding without a search."""
    from beam_decode import OFFSET, VOCAB_SIZE, to_text
    from scoring import clean

    best = frames.argmax(1)
    keep = best[np.r_[True, best[1:] != best[:-1]]] if len(best) else best
    return clean(to_text("".join(chr(k + OFFSET) for k in keep[keep != VOCAB_SIZE])))


_beam = {}


def beam_one(task):
    """Beam search for one utterance, then cleaning and merging of the list as in make_lists.py."""
    from ctc_decoders import ctc_beam_search_decoder

    from beam_decode import OFFSET, VOCAB_SIZE, scorer, to_text
    from scoring import clean

    folder, i, lm, weights = task
    if folder not in _beam:
        _beam[folder] = np.load(f"{folder}/frames.npy", mmap_mode="r"), np.load(f"{folder}/offsets.npy")
    frames, offsets = _beam[folder]
    ext = scorer(lm, *weights) if weights else None
    start = time.perf_counter()
    probs = np.exp(np.asarray(frames[offsets[i] : offsets[i + 1]], dtype=np.float64))
    probs /= probs.sum(-1, keepdims=True)
    beams = ctc_beam_search_decoder(probs, [chr(k + OFFSET) for k in range(VOCAB_SIZE)], beam_size=100, cutoff_prob=1.0, cutoff_top_n=40, ext_scoring_func=ext)
    merged = {}
    for score, coded in beams:
        text = clean(to_text(coded))
        merged[text] = np.logaddexp(merged[text], score) if text in merged else score
    best = sorted(merged, key=merged.get, reverse=True)
    return i, best[0], len(best), time.perf_counter() - start


def beam(sample, folder):
    lm = str(PAPER / "models/artur_4gram_events.binary")
    for name, weights in (("beam", (0.0, 0.0)), ("beam_4gram", (1.25, 0.5)), ("beam_without_early_stop", None)):
        if (folder / f"{name}.json").exists():
            continue
        order = sorted(range(len(sample)), key=lambda i: -sample[i]["duration"])
        with mp.get_context("spawn").Pool(CORES) as pool:
            pool.map(beam_one, [(str(folder), i, lm, weights) for i in order[-4 * CORES :]], chunksize=1)  # loads the modules
            batch = []
            for _ in range(3):
                start = time.perf_counter()
                out = pool.map(beam_one, [(str(folder), i, lm, weights) for i in order], chunksize=4)
                batch.append(time.perf_counter() - start)
        beam_one((str(folder), 0, lm, weights))
        single = [beam_one((str(folder), i, lm, weights))[3] for i, s in enumerate(sample) if s["single"]]
        first = {i: t for i, t, _, _ in out}
        same = np.mean([first[i] == s["texts_4gram" if name == "beam_4gram" else "texts"][0] for i, s in enumerate(sample)])
        save(name, folder, batch=batch, single=single, output=[first[i] for i in range(len(sample))], same_as_paper=float(same))


def words(sample, folder, name):
    """Rescoring with a word n-gram model of KenLM on one processor core."""
    from ngram_score import Scorer

    score = Scorer(str(PAPER / f"models/words_{name}.binary"))
    scoring_stage(f"Words-{name}", sample, folder, lambda texts: np.array([score(t) for t in texts]))


def families(name, sample):
    """Lists to rescore with a model: the plain ones with 100 and 10 hypotheses and, for the models that were used on them, those of the two fusions."""
    combined = PAPER / f"results/rescoring_combined/words__{name}+Words-all.pkl"
    return [("", 100), ("", 10)] + ([("_4gram", 100)] if name in ("SlovenianGPT", "GaMS-1B") else []) + ([("_words", 100)] + [("_words", 10)] * (name == "SlovenianGPT") if "texts_words" in sample[0] and combined.exists() else [])


def scoring_stage(name, sample, folder, score):
    """`score` gets a list of texts and returns one value per text. The timed part ends with the chosen transcript of every utterance."""
    for tail, n in families(name, sample):
        stage = f"{name}{tail}_n{n}"
        if (folder / f"{stage}.json").exists():
            continue
        lists = [s["texts" + tail][:n] for s in sample]
        first = [np.array(s["first_pass" + tail][:n]) for s in sample]
        if tail == "_words":  # the scores of the word 4-gram model are known from the search
            known, r = np.load(PAPER / f"scores/words/{name}.npy", mmap_mode="r"), pickle.load(open(PAPER / f"results/rescoring_combined{'' if n == 100 else '_n10'}/words__{name}+Words-all.pkl", "rb"))
            first = [f + r["gamma"] * np.array(s["ngram_words"][:n]) for f, s in zip(first, sample)]
        else:
            known, r = np.load(PAPER / f"scores/{name}.npy", mmap_mode="r"), pickle.load(open(PAPER / f"results/rescoring/{'4gram' if tail else 'plain'}__{name}.pkl", "rb"))[n]

        def choose(values, texts, scores):
            return texts[int(np.argmax(scores + r["alpha"] * values + r["beta"] * np.array([len(t) for t in texts])))]

        old = [s.get("paper" + tail) or (s["texts" + tail], s["first_pass" + tail], s["text_ids" + tail], s.get("ngram_words")) for s in sample]  # the lists of the experiments
        everything = [t for x in lists for t in x]
        ends = np.cumsum([len(x) for x in lists])[:-1]
        for x in lists[:10]:
            score(x)
        batch = []
        for _ in range(3):
            start = clock()
            values = score(everything)
            out = [choose(v, x, f) for v, x, f in zip(np.split(values, ends), lists, first)]
            batch.append(clock() - start)
        single = []
        for x, f, s in zip(lists, first, sample):
            if s["single"]:
                start = clock()
                choose(score(x), x, f)
                single.append(clock() - start)
        paper = [choose(known[np.array(t[2][:n])], t[0][:n], np.array(t[1][:n]) + (r["gamma"] * np.array(t[3][:n]) if tail == "_words" else 0)) for t in old]
        save(stage, folder, batch=batch, single=single, hypotheses=len(everything), output=out, same_as_paper=float(np.mean([a == b for a, b in zip(out, paper)])))


def llm(sample, folder, name, model_name, tokenizer_name):
    import torch
    from transformers import AutoModelForCausalLM

    import llm_score

    def encode(tokenizer, texts):  # as in llm_score.py, without its self-check
        ids = tokenizer.tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        bos, eos = ([] if t is None else [t] for t in (tokenizer.bos_id, tokenizer.eos_id))
        return [bos + x + eos for x in ids]

    llm_score.encode = encode
    llm_score.print = lambda *a, **k: None
    tokenizer = llm_score.CustomTokenizer(tokenizer_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, is_decoder=True, attn_implementation="flash_attention_2", dtype=torch.bfloat16, device_map={"": 0}).eval()
    a = SimpleNamespace(llm=model_name, max_batch=2048, budget=49152, head_chunk=8192, bf16_logsoftmax=False)
    with torch.inference_mode():
        scoring_stage(name, sample, folder, lambda texts: llm_score.score(a, model, tokenizer, texts))


def fusion(sample, folder, name):
    """Beam search of tools/word_beam with a word n-gram model, or without a model ("-")."""
    import subprocess

    stage = "beam_words" if name != "-" else "beam_program_without_model"
    model = str(PAPER / f"models/words_{name}.binary") if name != "-" else "-"
    np.save(folder / "offsets64.npy", np.load(folder / "offsets.npy").astype(np.int64))
    ones = np.array([i for i, s in enumerate(sample) if s["single"]])
    subprocess.run(word_beam(folder, name, f"times={folder / stage}", output=str(folder / f"{stage}.tsv")), check=True)
    batch = [float(x) for x in open(folder / f"{stage}.batch").read().split()]
    single = np.array([float(x) for x in open(folder / f"{stage}.single").read().split()])[ones].tolist()
    save(stage, folder, batch=batch, single=single, model_gb=os.path.getsize(model) / 1e9 if name != "-" else 0)


def treescore(sample, folder, name, model_name, tokenizer_name):
    """Rescoring of 100 hypotheses with shared beginnings."""
    import llm_score
    from tree_model import TreeScorer

    scorer = TreeScorer(model_name, llm_score.CustomTokenizer(tokenizer_name))
    r = pickle.load(open(PAPER / f"results/rescoring/plain__{name}.pkl", "rb"))[100]
    lists, first = [s["texts"][:100] for s in sample], [np.array(s["first_pass"][:100]) for s in sample]
    choose = lambda v, x, f: x[int(np.argmax(f + r["alpha"] * v + r["beta"] * np.array([len(t) for t in x])))]  # noqa: E731
    for x in lists[:10]:
        scorer.score([x])
    batch, single = [], []
    for _ in range(3):
        start = clock()
        values = scorer.score(lists)
        out = [choose(*z) for z in zip(values, lists, first)]
        batch.append(clock() - start)
    for x, f, s in zip(lists, first, sample):
        if s["single"]:
            start = clock()
            choose(scorer.score([x])[0], x, f)
            single.append(clock() - start)
    known = np.load(PAPER / f"scores/{name}.npy", mmap_mode="r")
    paper = [choose(known[np.array(t[2][:100])], t[0][:100], np.array(t[1][:100])) for t in (s.get("paper") or (s["texts"], s["first_pass"], s["text_ids"]) for s in sample)]
    save(f"{name}_tree_n100", folder, batch=batch, single=single, output=out, same_as_paper=float(np.mean([a == b for a, b in zip(out, paper)])))


def chain(sample, folder, name, model_name, tokenizer_name, search="plain"):
    """The whole system for one utterance at a time: samples of the sound in memory -> recogniser -> beam search (a second program that waits for the
    frames) -> list -> LLM -> transcript. The recogniser and the LLM stay on the GPU together."""
    import subprocess

    sys.path.insert(0, "/home_ro/slollmasr")
    import utils.logger  # noqa: F401  (before NeMo, see salm_dev.py)
    import llm_score
    import nemo.collections.asr as nemo_asr
    import torch
    from transformers import AutoModelForCausalLM

    from logprobs import Audio, collate

    asr = nemo_asr.models.ASRModel.restore_from("/home_ro/models/asr/conformer_ctc_bpe.nemo", map_location="cuda").eval().float()
    asr.preprocessor.featurizer.dither, asr.preprocessor.featurizer.pad_to = 0.0, 0
    entries = [dict(audio_filepath=s["audio"], duration=s["duration"]) for s in sample]
    audio = [Audio(entries)[i] for i in range(len(entries))]
    tokenizer = llm_score.CustomTokenizer(tokenizer_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, is_decoder=True, attn_implementation="flash_attention_2", dtype=torch.bfloat16, device_map={"": 0}).eval()
    a = SimpleNamespace(llm=model_name, max_batch=2048, budget=49152, head_chunk=8192, bf16_logsoftmax=False)
    ids = lambda texts: [[tokenizer.bos_id] + x + [tokenizer.eos_id] for x in tokenizer.tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]]  # noqa: E731
    llm_score.encode, llm_score.print = (lambda _, texts: ids(texts)), (lambda *x, **k: None)
    fused = search == "fusion"
    r = pickle.load(open(PAPER / f"results/rescoring_combined/words__{name}+Words-all.pkl", "rb")) if fused else pickle.load(open(PAPER / f"results/rescoring/plain__{name}.pkl", "rb"))[100] | dict(gamma=0)
    w = json.load(open(PAPER / "results/fusion/words.json")) if fused else dict(alpha=0, beta=0)
    beam = subprocess.Popen(word_beam(folder, "full" if fused else "-", output="serve", threads=1), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    while beam.stdout.readline() != b"ready\n":
        assert beam.poll() is None

    @torch.inference_mode()
    def run(i):
        _, x, n = collate([audio[i]])
        y, m, _ = asr(input_signal=x.cuda(), input_signal_length=n.cuda())
        frames = y[0, : int(m[0])].float().cpu().numpy()
        beam.stdin.write(np.int64(len(frames)).tobytes() + frames.tobytes())
        beam.stdin.flush()
        rows = []
        while (line := beam.stdout.readline()) != b"\n":
            rows.append(line.decode().rstrip("\n").split("\t"))
        score, lm, chars = (np.array([float(x[k]) for x in rows]) for k in range(3))
        texts = [x[3] for x in rows]
        values = llm_score.score(a, model, tokenizer, texts)
        return texts[int(np.argmax(score - w["alpha"] * lm - w["beta"] * chars + r["alpha"] * values + r["gamma"] * lm + r["beta"] * chars))]

    for i in range(20):
        run(i)
    single, out = [], []
    for i, s in enumerate(sample):
        if s["single"]:
            start = clock()
            out.append(run(i))
            single.append(clock() - start)
    beam.stdin.close()
    from scoring import clean, word_errors

    refs = [clean(json.loads(line)["text"]) for line in open(PAPER / "work/speed_references.txt", encoding="utf-8")] if (PAPER / "work/speed_references.txt").exists() else None
    save(f"chain_{name}{'_fusion' if fused else ''}", folder, batch=[sum(single)], single=single, output=out, errors=sum(word_errors(a, b) for a, b in zip([t for t, s in zip(refs, sample) if s["single"]], out)) if refs else None)


def mlm(sample, folder, model_name):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    import masked_score

    masked_score.print = lambda *a, **k: None
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name, dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    with torch.inference_mode():
        scoring_stage("SloBERTa", sample, folder, lambda texts: masked_score.score(model, tokenizer, texts))


def salm(sample, folder, variant):
    sys.path.insert(0, "/home_ro/slollmasr")
    import utils.logger  # noqa: F401  (before NeMo, see salm_dev.py)
    import prompting.sanitize_string  # noqa: F401
    import soundfile as sf
    import torch
    from transformers import GenerationConfig

    from scoring import clean_prompted, unbroken
    from speechlm.salm_speechlm import SalmSpeechLM

    lm = SalmSpeechLM(f"aklemen/{variant}", 32, [107] if "gams" in variant else None)
    audio = [torch.from_numpy(sf.read(s["audio"], dtype="float32")[0]) for s in sample]
    from salm_instruction import EARLY, LATER

    prompt = [{"role": "user", "content": f"{EARLY if variant.startswith('conformer-ctc-') else LATER} {lm.model.audio_locator_tag}"}]
    config = GenerationConfig(max_new_tokens=256, bos_token_id=lm.model.text_bos_id, eos_token_id=lm.eos_tokens, pad_token_id=lm.model.text_pad_id, do_sample=False)

    @torch.inference_mode()
    def run(ids):
        x = torch.nn.utils.rnn.pad_sequence([audio[i] for i in ids], batch_first=True)
        answers = lm.model.generate(prompts=[prompt] * len(ids), audios=x.cuda(), audio_lens=torch.tensor([len(audio[i]) for i in ids]).cuda(), generation_config=config).cpu()
        texts = [clean_prompted(prompting.sanitize_string.sanitize_string(lm.model.tokenizer.ids_to_text(lm._truncate_to_eos(a)))) for a in answers]
        return [unbroken(t, sample[i]["texts"][:10]) for t, i in zip(texts, ids)]  # the rule for broken answers, with the list of the recogniser

    order = sorted(range(len(sample)), key=lambda i: -sample[i]["duration"])
    for i in range(5):
        run([i])
    batch, out = [], {}
    for _ in range(3):
        start = clock()
        for k in range(0, len(order), 32):
            out.update(zip(order[k : k + 32], run(order[k : k + 32])))
        batch.append(clock() - start)
    single = []
    for i, s in enumerate(sample):
        if s["single"]:
            start = clock()
            run([i])
            single.append(clock() - start)
    save("salm" if variant == "conformer-gams-9b-adapter-d2048" else f"salm_{variant}", folder, batch=batch, single=single, output=[out[i] for i in range(len(sample))])


if __name__ == "__main__":
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else 0
    folder = PAPER / "results" / args[args.index("--out") + 1]
    folder.mkdir(parents=True, exist_ok=True)
    data = emitted(load_sample(limit), folder)
    stage, *rest = args[0].split("=")
    done = {"recogniser": "greedy", "beam": "beam_without_early_stop", "salm": "salm" if rest and rest[0] == "conformer-gams-9b-adapter-d2048" else f"salm_{rest[0] if rest else ''}",
            "fusion": "beam_words" if rest and rest[0] != "-" else "beam_program_without_model", "tree": f"{rest[0] if rest else ''}_tree_n100", "chain": f"chain_{rest[0] if rest else ''}{'_fusion' if len(rest) > 3 else ''}", "mlm": "SloBERTa_n10", "words": f"Words-{rest[0]}_n10" if rest else "", "llm": "{}{}_n{}".format(rest[0], *families(rest[0], data)[-1]) if rest else ""}[stage]
    if (folder / f"{done}.json").exists():
        print(stage, *rest, "is already done")
        sys.exit()
    try:
        {"recogniser": recogniser, "beam": beam, "salm": salm, "mlm": mlm, "words": words, "llm": llm, "fusion": fusion, "tree": treescore, "chain": chain}[stage](data, folder, *rest)
    except Exception:
        traceback.print_exc()
        print("FAILED:", args, flush=True)
