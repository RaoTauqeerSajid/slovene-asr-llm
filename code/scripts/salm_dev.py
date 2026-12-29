"""SALM variants on ARTUR dev, with the thesis's own inference class, so that one variant can be chosen without test data.
Usage: salm_dev.py <variant>[,<variant>...]      writes results/salm_dev/<variant>.parquet (utt, text)"""
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, "/home_ro/slollmasr")
# These two come first: NeMo loads a library (cutlass) that puts another package called "utils" on the path and would hide this one.
import utils.logger  # noqa: E402, F401
import prompting.sanitize_string  # noqa: E402, F401
from speechlm.salm_speechlm import SalmSpeechLM  # noqa: E402

from salm_instruction import set_instruction  # noqa: E402

DEV = "/home_ro/manifests/artur/dev_without_utterance_AJO-3114-500056-0202.nemo"
OUT = Path("/paper/results/salm_dev")
OUT.mkdir(parents=True, exist_ok=True)
for variant in sys.argv[1].split(","):
    if (OUT / f"{variant}.parquet").exists():
        continue
    set_instruction(SalmSpeechLM, variant)
    # The GaMS variants were run with token 107 as an extra end mark; the SlovenianGPT ones were not.
    model = SalmSpeechLM(f"aklemen/{variant}", 32, [107] if "gams" in variant else None)
    texts, seconds = model.run(DEV)
    pd.DataFrame({"utt": range(len(texts)), "text": texts}).to_parquet(OUT / f"{variant}.parquet", index=False)
    print(f"{variant}: {len(texts)} utterances in {seconds:.0f} s", flush=True)
    del model
    torch.cuda.empty_cache()
