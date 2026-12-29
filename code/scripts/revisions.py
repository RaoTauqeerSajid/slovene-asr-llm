"""Hugging Face identifiers and revisions (commits) of all models of the study. Usage: revisions.py        writes results/tables/revisions.csv"""
import glob
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
HUB = HERE.parent / ".cache/huggingface/hub"
CACHED = {  # name in the paper, use, identifier
    "GaMS-1B": ("rescoring", "cjvt/GaMS-1B"), "GaMS-2B": ("rescoring", "cjvt/GaMS-2B"), "SlovenianGPT": ("rescoring", "gordicaleksa/SlovenianGPT"), "GaMS-9B": ("rescoring", "cjvt/GaMS-9B"),
    "Llama 3.1 8B": ("rescoring", "meta-llama/Llama-3.1-8B"), "EuroLLM-9B": ("rescoring", "utter-project/EuroLLM-9B"), "Gemma 2 9B": ("rescoring", "google/gemma-2-9b"), "Gemma 3 12B": ("rescoring", "google/gemma-3-12b-pt"),
    "Gemma 2 27B": ("rescoring", "google/gemma-2-27b"), "Gemma 3 27B": ("rescoring", "google/gemma-3-27b-pt"), "SloBERTa 2.0": ("masked rescoring", "EMBEDDIA/sloberta"),
    "Gemma 2 9B, instruction-tuned": ("prompting", "google/gemma-2-9b-it"), "Gemma 3 12B, instruction-tuned": ("prompting", "google/gemma-3-12b-it"), "Gemma 3 27B, instruction-tuned": ("prompting", "google/gemma-3-27b-it"), "Gemma 2 27B, instruction-tuned": ("prompting", "google/gemma-2-27b-it"),
    "GaMS-9B, instruction-tuned": ("prompting", "cjvt/GaMS-9B-Instruct"), "EuroLLM-9B, instruction-tuned": ("prompting", "utter-project/EuroLLM-9B-Instruct"), "Llama 3.1 8B, instruction-tuned": ("prompting", "meta-llama/Llama-3.1-8B-Instruct"),
    "GaMS-9B, two recognisers": ("mapping", "aklemen/gams-9b-whisper-ctc-h2t"), "SlovenianGPT, one recogniser": ("mapping", "aklemen/sloveniangpt-ctc-h2t-128-64"),
    "SlovenianGPT, two recognisers": ("mapping", "aklemen/sloveniangpt-whisper-ctc-h2t-128-64")}
FOLDERS = {"Llama 3.1 70B": ("rescoring", "meta-llama/Llama-3.1-70B", "llama-3.1-70b"), "Llama 3.3 70B, instruction-tuned": ("prompting", "meta-llama/Llama-3.3-70B-Instruct", "llama-3.3-70b-instruct"), "GaMS3-12B": ("rescoring", "cjvt/GaMS3-12B", "gams3-12b"), "GaMS-27B": ("rescoring", "cjvt/GaMS-27B", "gams-27b"), "Gemma 2 2B": ("rescoring", "google/gemma-2-2b", "gemma-2-2b"), "Canary-1B-v2": ("second recogniser", "nvidia/canary-1b-v2", "canary-1b-v2"), "GaMS3-12B, instruction-tuned": ("prompting", "cjvt/GaMS3-12B-Instruct", "GaMS3-12B-Instruct"),
           "Whisper large-v3": ("recogniser for comparison", "openai/whisper-large-v3", "whisper-large-v3"), "Parakeet-TDT-0.6B-v3": ("recogniser for comparison", "nvidia/parakeet-tdt-0.6b-v3", "parakeet-tdt-0.6b-v3")}
HASHES = {"OPT 1.3B": ("rescoring", "facebook/opt-1.3b"), "Mistral 7B": ("rescoring", "mistralai/Mistral-7B-v0.1")}  # revision found by comparing the hashes of the weight files with the public record
VERIFIED = {"OPT 1.3B": "3f5c25d0bc631cb57ac65913f76e22c2dfb61d62", "Mistral 7B": "27d67f1b5f57dc0953326b2601d68371d40ea8da"}
rows = []
for name, (use, repository) in CACHED.items():
    rows.append(dict(model=name, use=use, repository=repository, revision=(HUB / f"models--{repository.replace('/', '--')}/refs/main").read_text().strip()))
rows.append(dict(model="RSDO-DS2-ASR-E2E 2.0", use="main recogniser", repository="CLARIN.SI, hdl.handle.net/11356/1737", revision="19727db747b2e3baf4548472a675b57fb7289389d2e3ec9e391e824c96cab97c"))  # sha256sum ../models/asr/conformer_ctc_bpe.nemo
# state after 3,000 steps of the regular training run, stored as an adapter (../exp/training/h2t/gams-9b-ctc-h2t-128-64/2025-08-31___22-52-04_349); not on Hugging Face
rows.append(dict(model="GaMS-9B, one recogniser", use="mapping", repository="released files (adapter for cjvt/GaMS-9B)", revision="26ad876db69f1e6542e5f02a7fdb530e9c92d1cb2f198e40f4453b71bf188ea0"))
for name, (use, repository, folder) in FOLDERS.items():
    found = {Path(f).read_text().split("\n")[0] for f in glob.glob(str(HERE / f"models/{folder}/.cache/huggingface/download/*.metadata"))}
    if not found and name.startswith("GaMS3-12B, "):  # downloaded without the metadata; the revision was noted then
        found = {(HERE / "work/round3/gams3_instruct_revision.txt").read_text().strip()}
    assert len(found) == 1, (name, found)
    if found:
        rows.append(dict(model=name, use=use, repository=repository, revision=found.pop()))
for f in sorted(HUB.glob("models--aklemen--conformer-*")):
    rows.append(dict(model=f.name.split("--")[-1], use="speech-augmented LLM", repository=f"aklemen/{f.name.split('--')[-1]}", revision=(f / "refs/main").read_text().strip()))
for name, (use, repository) in HASHES.items():
    rows.append(dict(model=name, use=use, repository=repository, revision=VERIFIED.get(name, "")))
t = pd.DataFrame(rows)
t.to_csv(HERE / "results/tables/revisions.csv", index=False)
print(t.to_string(index=False))
