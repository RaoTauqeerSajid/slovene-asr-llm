"""Does the order of the n-gram models matter? WER of the searches with models of order 3 to 6 (order_*.sbatch) and paired bootstrap against order 4.
Writes results/tables/ngram_order.csv and work/round13/order_rows.tex. Usage: order_table.py [subword] [word]"""
import json, math, pickle, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
from evaluate import TESTS, WORDS, bootstrap, interval
from make_lists import MANIFESTS, one_set
from scoring import clean
HERE = Path("."); kinds = sys.argv[1:] or ["subword", "word"]
dev_words = sum(len(clean(json.loads(x)["text"]).split()) for x in open(MANIFESTS["ARTUR-dev"], encoding="utf-8"))
def first(job):
    f = one_set(*job); return job, f[f["rank"] == 0].sort_values("utt").errors.to_numpy()
def counts(log, o):  # number of n-grams of a model from the head of its ARPA file
    t = Path(log).read_text(); return sum(int(re.findall(rf"^ngram {k}=(\d+)", t, re.M)[-1]) for k in range(1, o + 1)) / 1e6
S = []
if "subword" in kinds:
    names = {3: "subword_o3", 4: "4gram", 5: "subword_o5", 6: "subword_o6"}
    with ProcessPoolExecutor(8) as pool: E = dict(pool.map(first, [(n, c) for n in names.values() for c in (*TESTS, "ARTUR-dev")]))
    for o, n in names.items():
        w = pd.read_csv(f"results/sweep_artur_{'4gram_events' if o == 4 else f'o{o}'}_width10.csv").iloc[0]
        S.append(dict(kind="subword", order=o, ngrams=counts("logs/csl-order-sub-262691.log", o), alpha=w.alpha / math.log(10), beta=w.beta, dev=100 * E[n, "ARTUR-dev"].sum() / dev_words, errors={c: E[n, c] for c in TESTS}))
if "word" in kinds:
    logs = {3: "logs/csl-order-build-262693.log", 4: "logs/csl-ngvocab-259333.log", 5: "logs/csl-order-build-262695.log", 6: "logs/csl-order-build-262697.log"}
    for o in (3, 4, 5, 6):
        n = "words_10pct" if o == 4 else f"words_10pct_o{o}"
        w, x = (json.load(open(f"results/fusion/{n}{t}.json")) for t in ("", "_wer"))
        size = sum(map(int, re.findall(r"^ngram \d=(\d+)", re.split(r"(?=\\data\\)", Path(logs[4]).read_text())[-1] if o == 4 else Path(logs[o]).read_text(), re.M)[:o])) / 1e6
        S.append(dict(kind="word", order=o, ngrams=size, alpha=w["alpha"], beta=w["beta"], dev=x["ARTUR-dev"], errors={c: pickle.load(open(f"results/fusion/{n}_errors.pkl", "rb"))[c] for c in TESTS}))
draws = bootstrap(S); rows = []
for i, s in enumerate(S):
    j = next(k for k, t in enumerate(S) if t["kind"] == s["kind"] and t["order"] == 4); d = draws[i] - draws[j]
    wer = {c: 100 * s["errors"][c].sum() / WORDS[c].sum() for c in TESTS}
    rows.append({k: s[k] for k in ("kind", "order", "ngrams", "alpha", "beta", "dev")} | wer | dict(mean=np.mean(list(wer.values()))) | (dict(difference=np.nan) if i == j else dict(zip(("low", "high"), interval(d)))))
t = pd.DataFrame(rows)
for k in t.kind.unique(): t.loc[t.kind == k, "difference"] = t[t.kind == k]["mean"] - t[(t.kind == k) & (t.order == 4)]["mean"].iloc[0]
t.to_csv("results/tables/ngram_order.csv", index=False); print(t.round(3).to_string(index=False))
f = lambda x, d=2: (lambda s: s.replace("-", "$-$") if float(s) else s.replace("-", ""))(f"{x:.{d}f}")
out, last = [], None
for r in t.itertuples():
    name = {"subword": "subword", "word": "word"}[r.kind] if r.kind != last else ""
    if last and r.kind != last: out.append(r"\addlinespace")
    last = r.kind; diff = "--" if r.order == 4 else f"{f(r.difference)} [{f(r.low)}, {f(r.high)}]"
    size = f"{r.ngrams:,.0f}" if r.ngrams >= 100 else f"{r.ngrams:.1f}"
    out.append(f"{name} & {r.order} & {size} & {f(r.alpha)} & {f(r.beta)} & {f(r.dev)} & " + " & ".join(f(getattr(r, c)) for c in TESTS) + f" & {f(r.mean)} & {diff} \\\\")
Path("work/round13/order_rows.tex").write_text("\n".join(out) + "\n"); print("\n".join(out))
