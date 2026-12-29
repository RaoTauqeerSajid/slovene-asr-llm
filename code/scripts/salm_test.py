"""The speech-augmented LLM on the test sets with the same code as on the development set, and on long recordings cut into pieces.

  salm_test.py <variant>            six test sets                    -> results/salm_test/<variant>/<set>.parquet (utt, text)
  salm_test.py <variant> --pieces   pieces from cut_long.py, joined  -> results/salm_test/<variant>/pieces.parquet (set, utt, text)

If the name of one of the two early models is given, the one of them with the lower WER on the development set is run (early_winner.py)."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home_ro/slollmasr")
import utils.logger  # noqa: E402, F401  (before NeMo, see salm_dev.py)
import prompting.sanitize_string  # noqa: E402, F401
from speechlm.salm_speechlm import SalmSpeechLM  # noqa: E402

from salm_instruction import set_instruction  # noqa: E402

SETS = {
    "ARTUR": "/dataset/artur/v1.0/nemo/test.nemo",
    "CV": "/dataset/commonvoice/v18.0/nemo/clean/all.nemo",
    "FLEURS": "/dataset/fleurs/nemo/clean/all.nemo",
    "GVL": "/dataset/GVL/v4.2/nemo/all.nemo",
    "Sofes": "/dataset/Sofes/v1.0/nemo/all.nemo",
    "VoxPopuli": "/dataset/voxpopuli/nemo/clean/all.nemo",
}
variant = sys.argv[1]
if variant.startswith("conformer-ctc-"):
    from early_winner import early_winner

    variant = early_winner()
out = Path("/paper/results/salm_test") / variant
out.mkdir(parents=True, exist_ok=True)
if "--pieces" in sys.argv and (out / "pieces.parquet").exists():
    sys.exit()
set_instruction(SalmSpeechLM, variant)
model = SalmSpeechLM(f"aklemen/{variant}", 32, [107] if "gams" in variant else None)
if "--pieces" in sys.argv:
    manifest = "/paper/work/pieces/pieces.nemo"
    pieces = [json.loads(line) for line in open(manifest, encoding="utf-8")]
    texts, seconds = model.run(manifest)
    f = pd.DataFrame([dict(set=p["set"], utt=p["utt"], piece=p["piece"], text=t) for p, t in zip(pieces, texts, strict=True)]).sort_values(["set", "utt", "piece"])
    f.groupby(["set", "utt"]).text.agg(" ".join).reset_index().to_parquet(out / "pieces.parquet", index=False)
    print(f"{variant}: {len(pieces)} pieces in {seconds:.0f} s", flush=True)
else:
    for name, manifest in SETS.items():
        if (out / f"{name}.parquet").exists():
            continue
        texts, seconds = model.run(manifest)
        pd.DataFrame({"utt": range(len(texts)), "text": texts}).to_parquet(out / f"{name}.parquet", index=False)
        print(f"{variant} {name}: {len(texts)} utterances in {seconds:.0f} s", flush=True)
