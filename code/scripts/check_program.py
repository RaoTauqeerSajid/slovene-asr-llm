"""Does our own search program give the lists of the OpenSeq2Seq decoder on complete test sets? Without a language model and without the early stop, both are
compared after cleaning and merging: first hypothesis, set of the hypotheses, largest difference of the scores, WER.
Usage: check_program.py run <threads>    the searches (standard library only, for a computing node)
       check_program.py compare          the comparison, one test set at a time; writes results/tables/check_program.csv"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    out = HERE / "lists/check_program"
    out.mkdir(exist_ok=True)
    if sys.argv[1] == "run":
        for c in ("ARTUR-dev", "ARTUR", "CV", "FLEURS", "GVL", "Sofes", "VoxPopuli"):
            subprocess.run([str(HERE / "tools/word_beam"), str(HERE / "work/pieces.txt"), str(HERE / f"logprobs/{c}.npy"), str(HERE / f"logprobs/{c}.offsets.npy"), "-", "100", sys.argv[2], "0:0", str(out / f"{c}_width100.tsv"), "exact"], check=True)
        sys.exit()
    import pandas as pd

    from make_lists import MANIFESTS, one_set

    known, rows = pd.read_parquet(HERE / "lists/plain_clean.parquet", columns=["set", "utt", "rank", "score", "text_id", "errors"]), []
    texts = pd.read_parquet(HERE / "work/texts.parquet").text
    for c in MANIFESTS:
        file = out / f"{c}_width100.tsv"
        raw = pd.read_csv(file, sep="\t", header=None, names=["utt", "score", "lm", "length", "text"], quoting=3, keep_default_na=False)
        raw.to_parquet(out / f"{c}_width100.parquet")
        new = one_set("check_program", c)
        old = known[known["set"] == c]
        old = old.assign(text=texts.iloc[old.text_id].to_numpy())
        both = new.merge(old, on=["utt", "text"], how="outer", suffixes=("", "_old"), indicator=True)
        a, b = (x[x["rank"] == 0].sort_values("utt") for x in (new, old))
        rows.append(dict(set=c, utterances=len(a), same_first=int((a.text.to_numpy() == b.text.to_numpy()).sum()), hypotheses=len(old), in_both=int((both._merge == "both").sum()), largest_score_difference=float((both.score - both.score_old).abs().max()), errors=int(a.errors.sum()), errors_old=int(b.errors.sum())))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(HERE / "results/tables/check_program.csv", index=False)
