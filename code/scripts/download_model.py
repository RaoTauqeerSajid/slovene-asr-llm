"""Download one model from Hugging Face into models/<folder>, with the login of the user. Only the safetensors weights, the configuration and the tokenizer.
Usage: download_model.py <repository> <folder>        (in a Slurm job; a stopped download continues)"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

repository, folder = sys.argv[1:]
target = Path(__file__).resolve().parents[1] / "models" / folder
snapshot_download(repository, local_dir=target, allow_patterns=["*.safetensors", "*.json", "tokenizer*", "LICENSE*", "USE_POLICY*"], ignore_patterns=["original/*"], max_workers=8)
print(folder, len(list(target.glob("*.safetensors"))), "weight files", round(sum(f.stat().st_size for f in target.glob("*.safetensors")) / 1e9, 1), "GB")
