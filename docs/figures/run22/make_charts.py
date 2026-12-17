"""Evaluation charts for the Denguide deck and paper (static PNGs, 200 dpi)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from pathlib import Path

OUT = Path("/home/claude/work/charts"); OUT.mkdir(exist_ok=True)
INK, MUTED, GRID, DARK, LIGHT = "#1B2A22", "#5F6B66", "#DDE5E0", "#0E3B2C", "#EAF5EE"
C = {"Qwen3-8B": "#1F7A4D", "Gemma 4 26B": "#E8962E", "Llama 3.3 70B": "#3B6FB6"}
CFG = {"Live app": "#8A8F8C", "Run 16": "#1F7A4D", "Run 18": "#E8962E", "Run 19": "#3B6FB6"}
TARGET = "#C0392B"
plt.rcParams.update({"font.family": "Inter", "font.size": 13, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "figure.dpi": 200})
MODELS = list(C)


def clean(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.tick_params(length=0)


def legend_models(fig, handles=None, labels=None, y=1.0):
    from matplotlib.patches import Patch
    h = handles or [Patch(color=c, label=m) for m, c in C.items()]
    h.append(plt.Line2D([0], [0], color=TARGET, lw=2, ls="--", label="Target"))
    fig.legend(handles=h, loc="upper center", ncol=len(h), frameon=False, bbox_to_anchor=(0.5, y), fontsize=12)


def grouped_hbar(fname, metrics, targets, values, xlim, fmt="{:.3f}", xlabel=None, size=(11, 5.6), lower_better=None):
    """metrics: list of names; values: {model: [..]}; target drawn as a dashed tick per metric."""
    fig, ax = plt.subplots(figsize=size)
    n, h = len(metrics), 0.24
    y = np.arange(n)[::-1]
    for j, m in enumerate(MODELS):
        ys = y + (1 - j) * (h + 0.03)
        ax.barh(ys, values[m], height=h, color=C[m], zorder=3)
        for yy, v in zip(ys, values[m]):
            ax.text(v + (xlim[1] - xlim[0]) * 0.008, yy, fmt.format(v), va="center", fontsize=10.5, color=INK)
    for yy, t in zip(y, targets):
        ax.plot([t, t], [yy - 0.45, yy + 0.45], color=TARGET, lw=2, ls="--", zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(metrics, fontsize=13)
    ax.set_xlim(*xlim); clean(ax)
    if xlabel: ax.set_xlabel(xlabel, color=MUTED)
    legend_models(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / fname, facecolor="white"); plt.close(fig)


# ---------------- Run 16 scorecard, one chart per rubric category (source: Run 16 / IEEE Table V)
V = {
    "retrieval": (["Precision@K", "Recall@K", "F1-score@K", "MRR"], [0.60, 0.80, 0.65, 0.70],
                  {m: [0.628, 0.837, 0.698, 0.779] for m in MODELS}),
    "lexical": (["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"], [0.40, 0.20, 0.35],
                {"Qwen3-8B": [0.453, 0.295, 0.383], "Gemma 4 26B": [0.505, 0.343, 0.439], "Llama 3.3 70B": [0.488, 0.326, 0.436]}),
    "semantic": (["BERTScore Precision", "BERTScore Recall", "BERTScore F1", "Cosine similarity"], [0.80, 0.80, 0.80, 0.75],
                 {"Qwen3-8B": [0.866, 0.897, 0.881, 0.897], "Gemma 4 26B": [0.881, 0.904, 0.892, 0.899], "Llama 3.3 70B": [0.884, 0.898, 0.890, 0.895]}),
    "ragas": (["Faithfulness", "Response relevancy", "Context precision", "Context recall", "Factual correctness"], [0.80, 0.80, 0.70, 0.80, 0.80],
              {"Qwen3-8B": [0.926, 0.946, 0.919, 0.870, 0.934], "Gemma 4 26B": [0.934, 0.954, 0.909, 0.886, 0.928], "Llama 3.3 70B": [0.938, 0.958, 0.916, 0.907, 0.938]}),
}
grouped_hbar("c01_retrieval.png", *V["retrieval"], xlim=(0, 1.0))
grouped_hbar("c02_lexical.png", *V["lexical"], xlim=(0, 0.6))
grouped_hbar("c03_semantic.png", *V["semantic"], xlim=(0.6, 1.0))
grouped_hbar("c04_ragas.png", *V["ragas"], xlim=(0.6, 1.0), size=(11, 6.2))
grouped_hbar("c05_judge.png", ["Correctness", "Completeness", "Relevance", "Coherence", "Hallucination-free"], [4, 4, 4, 4, 4],
             {"Qwen3-8B": [4.52, 4.38, 4.70, 4.84, 4.82], "Gemma 4 26B": [4.58, 4.44, 4.76, 4.88, 4.94],
              "Llama 3.3 70B": [4.62, 4.48, 4.78, 4.88, 4.94]}, xlim=(3.0, 5.0), fmt="{:.2f}", xlabel="Phi-4 judge score (1 to 5)", size=(11, 6.2))

# ---------------- Efficiency: small multiples, each with its own unit (no dual axis)
eff = [("Response latency (s)", [1.05, 1.96, 2.59], 15, "lower is better, target ≤ 15 s", "{:.2f}"),
       ("Generation speed (tokens/s)", [53.7, 31.4, 19.0], 5, "higher is better, target ≥ 5", "{:.1f}"),
       ("Time to first token (s)", [0.08, 0.15, 0.61], 3, "lower is better, target ≤ 3 s", "{:.2f}")]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
for ax, (title, vals, t, note, fmt) in zip(axes, eff):
    x = np.arange(3)
    ax.bar(x, vals, width=0.6, color=[C[m] for m in MODELS], zorder=3)
    for xx, v in zip(x, vals):
        ax.text(xx, v, fmt.format(v), ha="center", va="bottom", fontsize=11)
    ax.axhline(t, color=TARGET, lw=2, ls="--", zorder=4)
    ax.set_xticks(x); ax.set_xticklabels(["Qwen3-8B", "Gemma 4\n26B", "Llama 3.3\n70B"], fontsize=11)
    ax.set_title(title, fontsize=13, loc="left", color=INK, fontweight="semibold")
    ax.text(0, -0.30, note, transform=ax.transAxes, fontsize=10, color=MUTED)
    ax.set_ylim(0, max(max(vals), t) * 1.15); clean(ax, "y")
legend_models(fig)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT / "c06_efficiency.png", facecolor="white"); plt.close(fig)

# ---------------- Run 08 -> Run 16 retrieval
fig, ax = plt.subplots(figsize=(11, 5.2))
mets = ["Precision@K", "Recall@K", "F1-score@K", "MRR"]
r08, r16, tg = [0.407, 0.930, 0.57, 0.705], [0.628, 0.837, 0.698, 0.779], [0.60, 0.80, 0.65, 0.70]
x = np.arange(4); w = 0.34
ax.bar(x - w / 2 - 0.02, r08, w, color="#8A8F8C", zorder=3, label="Run 08 (first final test)")
ax.bar(x + w / 2 + 0.02, r16, w, color="#1F7A4D", zorder=3, label="Run 16 (final)")
for xx, a, b, t in zip(x, r08, r16, tg):
    ax.text(xx - w / 2 - 0.02, a + 0.015, f"{a:.3f}".rstrip("0") if a == 0.57 else f"{a:.3f}", ha="center", fontsize=11)
    ax.text(xx + w / 2 + 0.02, b + 0.015, f"{b:.3f}", ha="center", fontsize=11, fontweight="semibold")
    ax.plot([xx - 0.42, xx + 0.42], [t, t], color=TARGET, lw=2, ls="--", zorder=4)
ax.set_xticks(x); ax.set_xticklabels(mets, fontsize=13); ax.set_ylim(0, 1.05); clean(ax, "y")
h, l = ax.get_legend_handles_labels()
h.append(plt.Line2D([0], [0], color=TARGET, lw=2, ls="--")); l.append("Target")
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "c07_run08_run16.png", facecolor="white"); plt.close(fig)

# ---------------- Generalization: right passage sent to the LLM (hit rate), search step only
sets = ["Tuning set\n(dev v3)", "Fresh: stress v1", "Fresh: stress v2", "Fresh: Taglish v3"]
G = {"Live app": [0.818, 0.612, 0.522, 0.250], "Run 16": [0.818, 0.714, 0.630, 0.167],
     "Run 18": [0.939, 0.755, 0.696, 0.333], "Run 19": [0.939, 0.796, 0.717, 0.417]}
fig, ax = plt.subplots(figsize=(12, 5.6))
x = np.arange(4); w = 0.19
for j, (k, vals) in enumerate(G.items()):
    xs = x + (j - 1.5) * (w + 0.015)
    ax.bar(xs, vals, w, color=CFG[k], zorder=3, label=k)
    for xx, v in zip(xs, vals):
        ax.text(xx, v + 0.012, f"{v:.2f}", ha="center", fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(sets, fontsize=12.5); ax.set_ylim(0, 1.05)
ax.set_ylabel("Right passage sent to the LLM", color=MUTED); clean(ax, "y")
ax.axvline(0.5, color=GRID, lw=1.5)
fig.legend(loc="upper center", ncol=4, frameon=False, fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / "c08_generalization.png", facecolor="white"); plt.close(fig)

# ---------------- Trade-off: Taglish found vs off-topic refused before the LLM (small multiples)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
panels = [("Taglish v3: right passage found", [0.250, 0.167, 0.333, 0.417]),
          ("Taglish v3: off-topic refused at the gate", [0.875, 1.0, 1.0, 0.5]),
          ("Stress v2: off-topic refused at the gate", [0.375, 0.875, 0.25, 0.125])]
for ax, (title, vals) in zip(axes, panels):
    xx = np.arange(4)
    ax.bar(xx, vals, 0.6, color=list(CFG.values()), zorder=3)
    for a, v in zip(xx, vals):
        ax.text(a, v + 0.02, f"{v:.2f}", ha="center", fontsize=11)
    ax.set_xticks(xx); ax.set_xticklabels(list(CFG), fontsize=11)
    ax.set_title(title, fontsize=12.5, loc="left", fontweight="semibold"); ax.set_ylim(0, 1.12); clean(ax, "y")
fig.tight_layout(); fig.savefig(OUT / "c09_tradeoff.png", facecolor="white"); plt.close(fig)

# ---------------- Run 21: re-tuning the live app's settings
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
R21 = {"Live now\n(0.61, 2 passages)": ([0.522, 0.250], [3 / 8, 7 / 8]),
       "Run 21 pick\n(0.59, 1 passage)": ([0.565, 0.292], [3 / 8, 5 / 8]),
       "Exploratory\n(0.63, 4 passages)": ([0.587, 0.375], [7 / 8, 8 / 8])}
cols = ["#8A8F8C", "#1F7A4D", "#3B6FB6"]
for ax, (title, idx) in zip(axes, [("Right passage found", 0), ("Off-topic refused at the gate", 1)]):
    xx = np.arange(2); w = 0.26
    for j, (k, v) in enumerate(R21.items()):
        xs = xx + (j - 1) * (w + 0.02)
        ax.bar(xs, v[idx], w, color=cols[j], zorder=3, label=k.replace("\n", " "))
        for a, b in zip(xs, v[idx]):
            ax.text(a, b + 0.02, f"{b:.2f}", ha="center", fontsize=10.5)
    ax.set_xticks(xx); ax.set_xticklabels(["Stress v2", "Taglish v3"]); ax.set_ylim(0, 1.12)
    ax.set_title(title, loc="left", fontsize=13, fontweight="semibold"); clean(ax, "y")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig(OUT / "c10_run21.png", facecolor="white"); plt.close(fig)


# ---------------- Pipeline with evaluation metrics attached to each stage
def box(ax, x, y, w, h, text, fc, ec, tc=INK, fs=12, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="semibold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTED, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls))


fig, ax = plt.subplots(figsize=(16, 9)); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
W = 2.75
cols = [0.35, 3.45, 6.55, 9.65, 12.75]
stages = ["Query handling\nglossary terms added;\nRun 18: Taglish also\nsearched in English", "Dense retrieval\nBGE-M3, top 10 of\n187 chunks", "Reranker + gate\nbge-reranker-v2-m3;\nrefuse if top < 0.35;\nkeep 1–2 passages",
          "LLM generation\nQwen3-8B / Gemma 4 /\nLlama 3.3, Prompt v3.5", "Cited answer\nor fixed refusal\n(streamed)"]
ax.text(0.35, 8.55, "Online pipeline", fontsize=15, fontweight="bold", color=DARK)
ax.text(0.35, 8.1, "Question (English, Filipino or Taglish)  →", fontsize=11.5, color=MUTED)
for x, t in zip(cols, stages):
    box(ax, x, 5.7, W, 2.0, t, LIGHT, "#1F7A4D", fs=11.5)
for a, b in zip(cols, cols[1:]):
    arrow(ax, a + W, 6.7, b, 6.7, color=DARK)
ax.text(0.35, 4.75, "Evaluation (course rubric)", fontsize=15, fontweight="bold", color=DARK)
ev = {1: [("01 Retrieval\nPrecision@K, Recall@K,\nF1@K, MRR, nDCG@K", 2.0)],
      2: [("Refusal accuracy\nin-scope answered,\noff-topic refused", 2.0)],
      3: [("02 Lexical · 03 Semantic\nROUGE-1/2/L, BERTScore,\nE5 cosine", 1.25), ("04 RAGAS · 05 LLM judge\nfaithfulness, relevancy,\ncontext P/R, 5 judge scores", 1.25)],
      4: [("06 Efficiency\nlatency, time to first\ntoken, tokens/s, tokens", 2.0)]}
for c, items in ev.items():
    x = cols[c]; ytop = 4.3
    arrow(ax, x + W / 2, 5.7, x + W / 2, ytop + 0.05, color="#1F7A4D", ls="--")
    for t, h in items:
        box(ax, x, ytop - h, W, h, t, DARK, DARK, tc="white", fs=10.5 if h < 2 else 11)
        ytop -= h + 0.15
box(ax, cols[1], 0.35, cols[3] + W - cols[1], 0.95,
    "Compared with the ground truth: gold pages (01) · in-scope / off-topic labels (refusal)\nreference answers (02–05); RAGAS and judge scored by Phi-4, a 4th vendor",
    "white", MUTED, fs=11)
ax.text(cols[4] + W / 2, 0.82, "timed while the\nanswer streams", ha="center", va="center", fontsize=11, color=MUTED, style="italic")
fig.savefig(OUT / "c11_pipeline_metrics.png", facecolor="white", bbox_inches="tight"); plt.close(fig)
print("done", sorted(p.name for p in OUT.glob("*.png")))
