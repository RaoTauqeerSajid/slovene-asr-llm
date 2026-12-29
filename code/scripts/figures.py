"""Figures of the results section, drawn from the result files.
  Figure_2.pdf    mean WER against the size of the LLM; arrows lead from a general LLM to the model that was adapted from it
  Figure_S1.pdf   mean WER against the number of hypotheses, one line per language model (supplementary material)
  Figure_3.pdf    change of WER on each test set for the main methods
Colours follow the group (adapted / general) or the method; markers differ as well, so the figures also work in grey.
"""
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "manuscript"
BLUE, ORANGE, AQUA, INK, GREY, LINE = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#dddddd"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.edgecolor": LINE, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
TESTS = ["ARTUR", "CV", "FLEURS", "GVL", "Sofes", "VoxPopuli"]


def spread(values, gap):
    """Move label positions apart so that neighbours are at least `gap` away from each other."""
    order, pos = np.argsort(values), np.array(values, dtype=float)
    for _ in range(200):
        for a, b in zip(order[:-1], order[1:]):
            if pos[b] - pos[a] < gap:
                middle = (pos[a] + pos[b]) / 2
                pos[a], pos[b] = middle - gap / 2, middle + gap / 2
    return pos


PARAMETERS = {"OPT-1.3B": 1.3, "GaMS-1B": 1.5, "Gemma-2-2B": 2.6, "GaMS-2B": 2.6, "Mistral-7B": 7.2, "SlovenianGPT": 7.2, "Llama-3.1-8B": 8.0, "EuroLLM-9B": 9.2, "Gemma-2-9B": 9.2, "GaMS-9B": 9.2, "Gemma-3-12B": 11.8, "GaMS3-12B": 11.8,
              "Gemma-2-27B": 27.2, "GaMS-27B": 27.2, "Gemma-3-27B": 27.0, "Llama-3.1-70B": 70.6}


def mean_wer(scorer, n=100):
    file = HERE / f"results/rescoring/plain__{scorer}.pkl"
    return pickle.load(open(file, "rb"))[n]["mean_wer"] if file.exists() else None


# labels in Figure 2: text, position (parameters in billion, shift of the WER) and alignment
LABELS = {"OPT-1.3B": ("OPT 1.3B", 1.42, 0, "left", "center"), "GaMS-1B": ("GaMS-1B", 1.56, 0.05, "left", "bottom"), "Gemma-2-2B": ("Gemma 2 2B", 2.72, 0.05, "left", "bottom"), "GaMS-2B": ("GaMS-2B", 2.85, -0.065, "right", "top"), "Mistral-7B": ("Mistral 7B", 6.6, -0.04, "right", "top"),
          "SlovenianGPT": ("SlovenianGPT", 6.6, -0.02, "right", "center"), "Llama-3.1-8B": ("Llama 3.1 8B", 8.7, 0.03, "left", "center"), "EuroLLM-9B": ("EuroLLM-9B", 6.75, 0.03, "right", "center"), "Gemma-2-9B": ("Gemma 2 9B", 10.0, 0.045, "left", "center"), "GaMS-9B": ("GaMS-9B", 10.0, 0.075, "left", "center"),
          "Gemma-3-12B": ("Gemma 3\n12B", 12.4, -0.205, "left", "center"), "GaMS3-12B": ("GaMS3-12B", 12.9, -0.035, "left", "center"), "Gemma-2-27B": ("Gemma 2 27B", 30, 0.035, "left", "center"), "Gemma-3-27B": ("Gemma 3 27B", 37.5, -0.005, "left", "center"), "GaMS-27B": ("GaMS-27B", 30, -0.0, "left", "center"), "Llama-3.1-70B": ("Llama 3.1 70B", 81, 0.05, "right", "bottom")}
BEND = {"GaMS-9B": 0.28, "GaMS-27B": -0.55}  # arrows that pass another model of the same size are bent around it


def size():
    from compare import PARENTS

    wer = {s: w for s in PARAMETERS if (w := mean_wer(s)) is not None}
    fig, ax = plt.subplots(figsize=(3.46, 2.85))
    x = {s: np.log10(PARAMETERS[s]) for s in wer}
    main = pd.read_csv(HERE / "results/tables/list_limits.csv").query("N == 1 and kind == 'first hypothesis'").set_index("lists")["mean"]
    for value, label, side in [(main["plain"], "recogniser alone", 1)] + ([(main["words"], "word 4-gram fusion", -1)] if "words" in main.index else []):
        ax.axhline(value, color=GREY, lw=1, ls=(0, (6, 4)), zorder=1)
        ax.text(np.log10(1.03), value + 0.035 * side, f"{label}, {value:.2f}", color=GREY, fontsize=7, va="bottom" if side > 0 else "top", zorder=1.5)
    for family, colour in ((("GaMS-2B", "GaMS-9B", "GaMS-27B"), BLUE), (("Gemma-2-2B", "Gemma-2-9B", "Gemma-2-27B"), ORANGE), (("Gemma-3-12B", "Gemma-3-27B"), ORANGE)):
        f = [s for s in family if s in wer]
        ax.plot([x[s] for s in f], [wer[s] for s in f], color=colour, lw=1.3, ls="-" if "Gemma-3-27B" not in family else (0, (2, 1.5)), zorder=2)
    for a, b in PARENTS.items():
        if a in wer and b in wer:
            ax.annotate("", (x[a], wer[a] + 0.05), (x[b], wer[b] - 0.05), arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", connectionstyle=f"arc3,rad={BEND.get(a, 0)}", color=GREY, lw=0.8, shrinkA=0, shrinkB=0), zorder=2.2)
    if "EuroLLM-9B" in wer:  # its label stands on the other side of an arrow
        ax.plot([np.log10(6.85), x["EuroLLM-9B"]], [wer["EuroLLM-9B"] + 0.03, wer["EuroLLM-9B"]], color=LINE, lw=0.7, zorder=1.8)
    for s in wer:
        adapted = s in PARENTS
        ax.plot(x[s], wer[s], ls="", marker="o" if adapted else "s", ms=5.4 if adapted else 4.8, color=BLUE if adapted else ORANGE, mec="white", mew=0.8, zorder=3)
        if s in LABELS:
            label, at, up, ha, va = LABELS[s]
            ax.text(np.log10(at), wer[s] + up, label, fontsize=6.6, linespacing=0.95, ha=ha, va=va, zorder=4)
    for colour, marker, label in ((BLUE, "o", "adapted to Slovene"), (ORANGE, "s", "general")):
        ax.plot([], [], ls="", color=colour, marker=marker, ms=5, label=label)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.1, 1.0), ncol=2, frameon=False, fontsize=7, columnspacing=1.4, handletextpad=0.2)
    ticks = [1, 2, 5, 10, 20, 50]
    ax.set(xticks=np.log10(ticks), xticklabels=ticks, xlim=(0, np.log10(84)), ylim=(8.3, 10.8), xlabel="Parameters of the LLM (billion)", ylabel="Mean WER over six test sets (%)")
    ax.minorticks_off()
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.135, right=0.985, bottom=0.115, top=0.925)
    fig.savefig(OUT / "Figure_2.pdf")


def list_length():
    slovene, general, simple = (BLUE, "o", 5), (ORANGE, "s", 4.6), (GREY, "^", 5)
    models = [("SlovenianGPT", "SlovenianGPT", slovene), ("GaMS-1B", "GaMS-1B", slovene), ("GaMS-9B", "GaMS-9B", slovene), ("SloBERTa", "SloBERTa (masked)", slovene), ("EuroLLM-9B", "EuroLLM-9B", general),
              ("Gemma-3-27B", "Gemma 3 27B", general), ("Llama-3.1-70B", "Llama 3.1 70B", general), ("Gemma-3-12B", "Gemma 3 12B", general), ("Gemma-2-9B", "Gemma 2 9B", general), ("Llama-3.1-8B", "Llama 3.1 8B", general),
              ("Mistral-7B", "Mistral 7B", general), ("OPT-1.3B", "OPT 1.3B", general), ("Words-all", "word 4-gram", simple)]
    main = pd.read_csv(HERE / "results/tables/main_table.csv").set_index("method")["mean"]
    fig, ax = plt.subplots(figsize=(3.46, 3.5))
    x = np.log10([5, 10, 50, 100])
    ends = []
    for name, label, (colour, marker, size) in models:
        file = HERE / f"results/rescoring/plain__{name}.pkl"
        if not file.exists():
            print("figure 1: no result yet for", name)
            continue
        r = pickle.load(open(file, "rb"))
        y = [r[n]["mean_wer"] for n in (5, 10, 50, 100)]
        ax.plot(x, y, color=colour, lw=1.4, marker=marker, ms=size, mec="white", mew=0.8, solid_capstyle="round", zorder=3.5 if colour == GREY else 3)
        ends.append((label, y[-1]))
    for method, label, up in (("ASR alone", "recogniser alone", 0.02), ("ASR + 4-gram", "subword 4-gram fusion", 0.02), ("ASR + word 4-gram", "word 4-gram fusion", -0.03)):
        if method in main.index:
            ax.axhline(main[method], color=GREY, lw=1, ls=(0, (6, 4)), zorder=1)
            ax.text(x[0] - 0.06, main[method] + up, f"{label}, {main[method]:.2f}", color=GREY, fontsize=7, va="bottom" if up > 0 else "top", bbox=dict(fc="white", ec="none", pad=0.6), zorder=2)
    for (label, y), at in zip(ends, spread([y for _, y in ends], 0.118)):
        ax.plot([2.03, 2.09], [y, at], color=LINE, lw=0.7, clip_on=False)
        ax.text(2.105, at, label, fontsize=7, va="center")
    for (colour, marker, size), label in ((slovene, "trained on or adapted to Slovene"), (general, "general"), (simple, "word 4-gram rescoring")):
        ax.plot([], [], color=colour, marker=marker, ms=size, lw=1.4, label=label)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.02, 1.0), ncol=2, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
    ax.set(xticks=x, xticklabels=["5", "10", "50", "100"], xlim=(x[0] - 0.08, 2.05), ylim=(8.3, 10.8), xlabel="Largest number of hypotheses $N$", ylabel="Mean WER over six test sets (%)")
    ax.minorticks_off()
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    fig.subplots_adjust(left=0.135, right=0.72, bottom=0.105, top=0.905)
    fig.savefig(OUT / "Figure_S1.pdf")


def domains():
    t = pd.read_csv(HERE / "results/tables/pairs_by_set.csv")
    names = {"ARTUR": "ARTUR", "CV": "Common Voice", "FLEURS": "FLEURS", "GVL": "Gos VideoLectures", "Sofes": "Sofes", "VoxPopuli": "VoxPopuli"}
    # name, label, colour, marker, size, vertical shift (so that equal values do not hide each other)
    methods = [("SlovenianGPT", "causal rescoring", BLUE, "o", 5.2, 0.33), ("mapping", "hypotheses-to-transcript mapping", AQUA, "^", 5.4, 0.2), ("word fusion", "word 4-gram fusion", GREY, "v", 5.2, 0.07), ("subword fusion", "subword 4-gram fusion", GREY, "P", 4.8, -0.07),
               ("correction", "error correction", ORANGE, "s", 4.4, -0.2), ("speech", "speech-augmented LLM", INK, "D", 4.0, -0.33)]
    fig, ax = plt.subplots(figsize=(3.46, 3.15))
    y = np.arange(6)[::-1]
    for i in y:
        ax.axhspan(i - 0.45, i + 0.45, color="#f4f4f4", lw=0, zorder=0)
    ax.axvline(0, color=GREY, lw=1, zorder=1)
    for m, label, colour, marker, size, shift in methods:
        r = t[(t.system == m) & (t.against == "recogniser")].set_index("corpus").reindex(TESTS)
        if r.relative.isna().any():
            print("figure 3: no result yet for", m)
            continue
        ax.hlines(y + shift, r.relative_low, r.relative_high, color=colour, lw=1, zorder=2)
        ax.plot(r.relative, y + shift, ls="", marker=marker, ms=size, color=colour, mec="white", mew=0.8, label=label, zorder=3)
    ax.set(yticks=y, yticklabels=[names[c] for c in TESTS], ylim=(-0.6, 5.5), xlabel="Relative change of WER against the recogniser alone (%)")
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines["left"].set_visible(False)
    top = 70
    assert t[(t.against == "recogniser") & t.system.isin([m[0] for m in methods])].relative_high.max() < top
    ax.set_xticks([-40, -20, 0, 20, 40, 60], ["$-$40", "$-$20", "0", "+20", "+40", "+60"])
    ax.set_xlim(-52, top)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7, handletextpad=0.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.275, right=0.975, bottom=0.113, top=0.848)
    fig.savefig(OUT / "Figure_3.pdf")


if __name__ == "__main__":
    size()
    list_length()
    domains()
