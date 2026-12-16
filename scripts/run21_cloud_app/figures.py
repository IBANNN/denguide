"""Cloud app figures (Runs 21 and 22): one per course category plus the understanding checks. Labeled, numbered, target lines."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("RUN21_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "runs", "Run21_cloud_app_query_understanding")
OUT = os.path.abspath(OUT)
T = f"{OUT}/tables"; F = f"{OUT}/figures"
os.makedirs(F, exist_ok=True)
BEFORE, AFTER = "#f47230", "#257de0"        # validated pair (light surface); bars carry value labels
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 100})
SEARCH = os.environ.get("R17_SEARCH", "keyword")
SET_LABEL = {"clean": "Clean dev questions (as written in the guideline)", "messy": "Messy dev questions (typos, jumbled, Taglish, short)"}


def save(fig, name):
    fig.savefig(f"{F}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def header(fig, title, sub):
    h = fig.get_size_inches()[1]
    fig.text(0.01, 1 + 0.32 / h, title, ha="left", va="bottom", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.01, 1 + 0.15 / h, sub, ha="left", va="bottom", fontsize=9.5, color=INK2)

LBOX = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)


def style(ax, ymax, ylabel):
    ax.set_ylim(0, ymax); ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def grouped(ax, metrics, labels, vals_b, vals_a, targets, ymax, fmt="{:.2f}", higher=True):
    x = np.arange(len(metrics)); w = 0.36
    for off, vals, col, lab in ((-w / 2, vals_b, BEFORE, "Before fix"), (w / 2, vals_a, AFTER, "After fix")):
        if vals is None:
            continue
        v = np.array([np.nan if x is None else x for x in vals], dtype=float)
        bars = ax.bar(x + off, np.nan_to_num(v), w * 0.94, color=col, label=lab, zorder=2)
        for b, val in zip(bars, v):
            if not np.isnan(val):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ymax * 0.012, fmt.format(val),
                        ha="center", va="bottom", fontsize=8, color=INK, bbox=LBOX, zorder=4)
    for i, t in enumerate(targets):
        if t is None:
            continue
        ax.plot([i - 0.46, i + 0.46], [t, t], ls=(0, (4, 2)), color=INK, lw=1.3, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\ntarget {'≥' if higher else '≤'} {t:g}" if t is not None else l for l, t in zip(labels, targets)], fontsize=9 if len(labels) <= 4 else 8.5)
    style(ax, ymax, "")


def pick(df, system, st, cols):
    r = df[(df.system == system) & (df.set == st)]
    if "search" in r.columns:
        r = r[r.search == SEARCH]
    if r.empty:
        return None
    return [float(r.iloc[0][c]) if c in r.columns and pd.notna(r.iloc[0][c]) else None for c in cols]


def category_fig(num, cat, title, df, cols, labels, targets, ymax=1.12, ylabel="Score (0 to 1)", note="", fmt="{:.3f}"):
    fig, axes = plt.subplots(1, 2, figsize=(12.5 if len(cols) <= 4 else 15.5, 4.3), sharey=True)
    for ax, st in zip(axes, ("clean", "messy")):
        b, a = pick(df, "before", st, cols), pick(df, "after", st, cols)
        grouped(ax, cols, labels, b, a, targets, ymax, fmt=fmt)
        n = df[(df.set == st)]
        ax.set_title(SET_LABEL[st] + ("" if a is not None else "\n(after: not run yet)"), loc="left", fontsize=10)
        if b is None and a is None:
            ax.text(0.5, 0.5, "not run yet", transform=ax.transAxes, ha="center", color=INK2)
    axes[0].set_ylabel(ylabel)
    h, l = axes[1].get_legend_handles_labels()
    if h:
        axes[0].legend(h, l, loc="upper left", ncol=2, frameon=False, fontsize=9)
    header(fig, f"Figure {num}. Category {cat}: {title}",
           f"Dev set only (unseen set not used). Search: {SEARCH} (live app). Dashed line = course target. {note}")
    save(fig, f"Fig{num:02d}_Cat{cat}_{title.split(' (')[0].replace(' ', '_').replace('/', '-')}")


def main():
    R = pd.read_csv(f"{T}/cat01_retrieval.csv")
    R = R.rename(columns={"precision_at_k": "P", "recall_at_k": "R", "f1_at_k": "F1"})
    category_fig(1, "01", "Retrieval quality", R, ["P", "R", "F1", "mrr"],
                 ["Precision@K", "Recall@K (hit rate)", "F1@K", "MRR"], [0.60, 0.80, 0.65, 0.70],
                 note="In-scope questions. A piece counts only if it is a DOH CPG piece on a gold page.")
    S = pd.read_csv(f"{T}/answers_summary.csv") if os.path.exists(f"{T}/answers_summary.csv") else None
    if S is None:
        return
    category_fig(2, "02", "Lexical overlap (ROUGE)", S, ["rouge1_f1", "rouge2_f1", "rougeL_f1"],
                 ["ROUGE-1 F1", "ROUGE-2 F1", "ROUGE-L F1"], [0.40, 0.20, 0.35],
                 note="All questions. Citations stripped, as in Run 16.")
    if os.path.exists(f"{T}/cat03_semantic.csv"):
        M = pd.read_csv(f"{T}/cat03_semantic.csv").groupby(["system", "set", "search"]).mean(numeric_only=True).reset_index()
        category_fig(3, "03", "Semantic similarity", M, ["bertscore_p", "bertscore_r", "bertscore_f1", "cosine_sim"],
                     ["BERTScore P", "BERTScore R", "BERTScore F1", "Cosine (e5)"], [0.80, 0.80, 0.80, 0.75],
                     note="xlm-roberta-base and multilingual-e5-base, as in Run 16.")
    if os.path.exists(f"{T}/cat04_05_judge.csv"):
        J = pd.read_csv(f"{T}/cat04_05_judge.csv")
        if "in_scope" not in J.columns:
            J = J.merge(pd.read_csv(f"{T}/per_query_answers.csv")[["id", "system", "set", "search", "in_scope"]],
                        on=["id", "system", "set", "search"], how="left")
        for c in J.columns:
            if c.startswith(("judge_", "ragas_")) and c != "judge_rationale":
                J[c] = pd.to_numeric(J[c], errors="coerce")
        Jin = J.copy()
        G = J.groupby(["system", "set", "search"]).mean(numeric_only=True).reset_index()
        Gc = Jin[Jin.in_scope == 1].groupby(["system", "set", "search"]).mean(numeric_only=True).reset_index()
        for c in ("ragas_context_precision", "ragas_context_recall"):     # in-scope only, as in Run 16
            G[c] = G.merge(Gc[["system", "set", "search", c]], on=["system", "set", "search"], suffixes=("_x", ""))[c]
        judge = os.environ.get("R17_JUDGE", "gpt-oss-120b")
        category_fig(4, "04", "RAG quality (RAGAS-style)", G,
                     ["ragas_faithfulness", "ragas_response_relevancy", "ragas_context_precision", "ragas_context_recall", "ragas_factual_correctness"],
                     ["Faithfulness", "Relevancy", "Ctx precision", "Ctx recall", "Factual corr."],
                     [0.80, 0.80, 0.70, 0.80, 0.80], note=f"Judge: {judge}, Run 16 rubric prompt. Context metrics: in-scope only.")
        category_fig(5, "05", "LLM-as-a-judge", G,
                     ["judge_correctness", "judge_completeness", "judge_relevance", "judge_coherence", "judge_hallucination_free"],
                     ["Correctness", "Complete", "Relevance", "Coherence", "No halluc."],
                     [4, 4, 4, 4, 4], ymax=5.6, ylabel="Score (1 to 5)", fmt="{:.2f}", note=f"Judge: {judge}, Run 16 rubric prompt.")
    efficiency(S)
    understanding(S)
    by_style()
    rewrite_trigger()
    scorecard()


METRICS = [  # (category, label, table, column, target, higher_is_better)
    ("01 Retrieval", "Precision@K", "ret", "precision_at_k", 0.60, True),
    ("01 Retrieval", "Recall@K (hit rate)", "ret", "recall_at_k", 0.80, True),
    ("01 Retrieval", "F1@K", "ret", "f1_at_k", 0.65, True),
    ("01 Retrieval", "MRR", "ret", "mrr", 0.70, True),
    ("02 Lexical", "ROUGE-1 F1", "ans", "rouge1_f1", 0.40, True),
    ("02 Lexical", "ROUGE-2 F1", "ans", "rouge2_f1", 0.20, True),
    ("02 Lexical", "ROUGE-L F1", "ans", "rougeL_f1", 0.35, True),
    ("03 Semantic", "BERTScore P", "sem", "bertscore_p", 0.80, True),
    ("03 Semantic", "BERTScore R", "sem", "bertscore_r", 0.80, True),
    ("03 Semantic", "BERTScore F1", "sem", "bertscore_f1", 0.80, True),
    ("03 Semantic", "Cosine similarity", "sem", "cosine_sim", 0.75, True),
    ("04 RAGAS-style", "Faithfulness", "jud", "ragas_faithfulness", 0.80, True),
    ("04 RAGAS-style", "Response relevancy", "jud", "ragas_response_relevancy", 0.80, True),
    ("04 RAGAS-style", "Context precision", "jud", "ragas_context_precision", 0.70, True),
    ("04 RAGAS-style", "Context recall", "jud", "ragas_context_recall", 0.80, True),
    ("04 RAGAS-style", "Factual correctness", "jud", "ragas_factual_correctness", 0.80, True),
    ("05 LLM judge", "Correctness (1-5)", "jud", "judge_correctness", 4.0, True),
    ("05 LLM judge", "Completeness (1-5)", "jud", "judge_completeness", 4.0, True),
    ("05 LLM judge", "Relevance (1-5)", "jud", "judge_relevance", 4.0, True),
    ("05 LLM judge", "Coherence (1-5)", "jud", "judge_coherence", 4.0, True),
    ("05 LLM judge", "Hallucination-free (1-5)", "jud", "judge_hallucination_free", 4.0, True),
    ("06 Efficiency", "Response latency (s)", "ans", "latency_s_mean", 15.0, False),
    ("06 Efficiency", "Generation speed (tok/s)", "ans", "gen_tok_per_s_mean", 5.0, True),
    ("06 Efficiency", "Time to first token (s)", "ans", "ttft_s_mean", 3.0, False),
    ("06 Efficiency", "Whole question, 2 CPU threads (s)", "ans", "bench_app_s_t2", 15.0, False),
    ("06 Efficiency", "Tokens per answer", "ans", "total_tokens_mean", None, None),
]
COLS = [("clean", "before"), ("clean", "after"), ("messy", "before"), ("messy", "after")]


def _tables():
    t = {"ret": pd.read_csv(f"{T}/cat01_retrieval.csv"), "ans": pd.read_csv(f"{T}/answers_summary.csv")}
    if os.path.exists(f"{T}/cat03_semantic.csv"):
        t["sem"] = pd.read_csv(f"{T}/cat03_semantic.csv").groupby(["system", "set", "search"]).mean(numeric_only=True).reset_index()
    if os.path.exists(f"{T}/cat04_05_judge.csv"):
        J = pd.read_csv(f"{T}/cat04_05_judge.csv").merge(
            pd.read_csv(f"{T}/per_query_answers.csv")[["id", "system", "set", "search", "in_scope"]], on=["id", "system", "set", "search"])
        num = [c for c in J.columns if c.startswith(("judge_", "ragas_")) and c != "judge_rationale"]
        J[num] = J[num].apply(pd.to_numeric, errors="coerce")
        G = J.groupby(["system", "set", "search"])[num].mean().reset_index()
        Gi = J[J.in_scope == 1].groupby(["system", "set", "search"])[["ragas_context_precision", "ragas_context_recall"]].mean().reset_index()
        t["jud"] = G.drop(columns=["ragas_context_precision", "ragas_context_recall"]).merge(Gi, on=["system", "set", "search"])
    return t


def scorecard():
    t = _tables()
    rows = []
    for cat, lab, tab, col, tgt, hi in METRICS:
        r = {"category": cat, "metric": lab, "target": "report actual" if tgt is None else f"{'>=' if hi else '<='} {tgt:g}"}
        for st, sy in COLS:
            d = t.get(tab)
            v = np.nan
            if d is not None and col in d.columns:
                m = d[(d.system == sy) & (d.set == st) & (d.search == SEARCH)]
                v = float(m.iloc[0][col]) if len(m) and pd.notna(m.iloc[0][col]) else np.nan
            r[f"{st}_{sy}"] = v
            r[f"{st}_{sy}_meets"] = None if (tgt is None or np.isnan(v)) else bool(v >= tgt if hi else v <= tgt)
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(f"{T}/00_summary_vs_targets.csv", index=False)
    fig, ax = plt.subplots(figsize=(12.5, 0.36 * len(S) + 0.6))
    fig.subplots_adjust(top=0.99, bottom=0.01, left=0.01, right=0.99)
    ax.set_axis_off()
    xs = [0.0, 0.34, 0.47, 0.60, 0.73, 0.86]
    heads = ["Metric", "Target", "Clean\nbefore", "Clean\nafter", "Messy\nbefore", "Messy\nafter"]
    n = len(S) + 1
    for x, h in zip(xs, heads):
        ax.text(x + (0.005 if x == 0 else 0.06), 1 - 0.5 / n, h, ha="left" if x == 0 else "center", va="center", fontsize=9.5, fontweight="bold", color=INK, transform=ax.transAxes)
    prev = None
    for i, r in enumerate(S.itertuples(), start=1):
        y = 1 - (i + 0.5) / n
        if r.category != prev:
            ax.plot([0, 1], [1 - i / n, 1 - i / n], color="#bbbbbb", lw=0.8, transform=ax.transAxes)
            prev = r.category
        ax.text(0.005, y, f"{r.category[:2]}  {r.metric}", ha="left", va="center", fontsize=9, color=INK, transform=ax.transAxes)
        ax.text(xs[1] + 0.06, y, r.target, ha="center", va="center", fontsize=9, color=INK2, transform=ax.transAxes)
        for x, (st, sy) in zip(xs[2:], COLS):
            v, ok = getattr(r, f"{st}_{sy}"), getattr(r, f"{st}_{sy}_meets")
            if np.isnan(v):
                txt, fc = "not run yet", None
            else:
                val = f"{v:,.0f}" if abs(v) >= 100 else (f"{v:.3f}" if abs(v) <= 1 else f"{v:.2f}")
                txt = val if ok is None else (f"✓ {val}" if ok else f"✗ {val}")
                fc = None if ok is None else ("#d9f2df" if ok else "#fbdcdc")
            if fc:
                ax.add_patch(plt.Rectangle((x + 0.005, 1 - (i + 0.92) / n), 0.11, 0.84 / n, color=fc, transform=ax.transAxes, zorder=0))
            ax.text(x + 0.06, y, txt, ha="center", va="center", fontsize=9, color=INK if fc or not np.isnan(v) else INK2, transform=ax.transAxes)
    header(fig, "Figure 0. Scorecard: course targets, before vs after the fix",
           f"Dev set only. ✓ meets the target, ✗ below it. Search: {SEARCH} (live app). Answer model qwen/qwen3.8-27b. Judge gpt-oss-120b (Run 16 rubric).")
    save(fig, "Fig00_Scorecard_vs_targets")


def by_style():
    p = f"{T}/messy_by_style.csv"
    if not os.path.exists(p):
        return
    D = pd.read_csv(p); D = D[D.search == SEARCH]
    order = ["casual", "jumbled", "taglish", "short", "typo"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=True)
    for ax, (col, lab) in zip(axes, (("in_scope_answered", "Answered (not \"Not covered\")"), ("right_page_shown", "Answer shown with the right guideline page"))):
        x = np.arange(len(order)); w = 0.36
        for off, sy, c in ((-w / 2, "before", BEFORE), (w / 2, "after", AFTER)):
            r = D[D.system == sy].set_index("style").reindex(order)
            v = r[col].values.astype(float)
            bars = ax.bar(x + off, np.nan_to_num(v), w * 0.94, color=c, label=f"{sy.capitalize()} fix", zorder=2)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, "n/a" if np.isnan(val) else f"{val:.0%}", ha="center", va="bottom", fontsize=8)
        n = D[D.system == "after"].set_index("style").reindex(order)["n"].fillna(0).astype(int)
        ax.set_xticks(x); ax.set_xticklabels([f"{o}\n(n={k})" for o, k in zip(order, n)])
        ax.set_title(lab, fontsize=10, loc="left"); style(ax, 1.27, "")
        ax.set_yticks(np.linspace(0, 1, 6)); ax.set_yticklabels([f"{t:.0%}" for t in np.linspace(0, 1, 6)])
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    header(fig, "Figure 8. Messy questions by writing style (in-scope only; no course target)",
           f"Each messy question is a rewording of a dev question with known gold pages. Search: {SEARCH}.")
    save(fig, "Fig08_Messy_by_writing_style")


def rewrite_trigger():
    p = f"{T}/stage1_first_search_reranker.csv"
    if not os.path.exists(p):
        return
    D = pd.read_csv(p); D = D[D.search == SEARCH]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    rng = np.random.default_rng(7)
    rows = [("clean", 1, "Clean, in scope"), ("clean", 0, "Clean, out of scope"), ("messy", 1, "Messy, in scope"), ("messy", 0, "Messy, out of scope")]
    for i, (st, ins, lab) in enumerate(rows):
        v = D[(D.set == st) & (D.in_scope == ins)].top_ce.values
        y = np.full(len(v), len(rows) - 1 - i) + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(v, y, s=26, color=AFTER if ins else INK2, edgecolor="white", linewidth=0.6, zorder=3)
        k = int((v < 0.95).sum())
        ax.text(1.02, len(rows) - 1 - i, f"rewrite {k}/{len(v)}", va="center", fontsize=8.5, color=INK)
    for x, lab in ((0.35, "gate 0.35\n(no piece below it is used)"), (0.95, "0.95: skip the rewrite\nwhen the best piece is above it")):
        ax.axvline(x, ls=(0, (4, 2)), color=INK, lw=1.2)
        ax.text(x, len(rows) - 0.45, lab, ha="center", va="bottom", fontsize=8, bbox=LBOX)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows][::-1])
    ax.set_xlim(-0.02, 1.0); ax.set_xlabel("Best reranker score for the question as typed (first search)")
    ax.set_ylim(-0.6, len(rows) + 0.2)
    ax.xaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    header(fig, "Figure 9. When does the chatbot restate the question?",
           f"One dot per dev question. Below 0.95 the answer model restates it and the search runs again. Search: {SEARCH}.")
    save(fig, "Fig09_Rewrite_trigger")


def efficiency(S):
    S = S[S.search == SEARCH]
    groups = [(st, sy) for st in ("clean", "messy") for sy in ("before", "after")]
    names = [f"{'Clean' if st == 'clean' else 'Messy'}\n{sy}" for st, sy in groups]
    cols = [BEFORE if sy == "before" else AFTER for _, sy in groups]
    panels = [("latency_s_mean", "Response latency (s)", 15, False), ("ttft_s_mean", "Time to first token (s)", 3, False),
              ("gen_tok_per_s_mean", "Generation speed (tok/s)", 5, True), ("total_tokens_mean", "Tokens per answer (in + out)", None, None),
              ("bench_app_s_t4", "Whole question in the app (s), 4 CPU threads\nsearch + reranker + rewrite + answer", 15, False),
              ("bench_app_s_t2", "Whole question in the app (s), 2 CPU threads\nsame, on a smaller machine", 15, False)]
    if "bench_app_s_t4" not in S.columns:
        panels = panels[:4]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    axes = axes.ravel()
    fig.subplots_adjust(hspace=0.55, wspace=0.28)
    for ax, (col, lab, t, higher) in zip(axes, panels):
        v = []
        for st, sy in groups:
            r = S[(S.set == st) & (S.system == sy)]
            v.append(float(r.iloc[0][col]) if not r.empty and col in r and pd.notna(r.iloc[0][col]) else np.nan)
        v = np.array(v); top = np.nanmax(np.r_[v, t or 0]) * 1.25 if np.isfinite(np.nanmax(np.r_[v, 0])) else 1
        bars = ax.bar(range(4), np.nan_to_num(v), 0.62, color=cols, zorder=2)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.01,
                    "not run yet" if np.isnan(val) else (f"{val:,.0f}" if val >= 100 else f"{val:.2f}"), ha="center", va="bottom", fontsize=8, bbox=LBOX)
        if t is not None:
            ax.axhline(t, ls=(0, (4, 2)), color=INK, lw=1.3, zorder=3)
            ax.text(3.45, t, f"target {'≥' if higher else '≤'} {t:g}", va="bottom", ha="right", fontsize=8, bbox=LBOX)
        else:
            ax.text(0.02, 0.97, "Target: report actual", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
        ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8.5)
        ax.set_title(lab, fontsize=9.5, loc="left")
        style(ax, top, "")
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    header(fig, "Figure 6. Category 06: Computational efficiency",
           f"Groq free tier, answer model qwen/qwen3.8-27b. Top row and tokens: the answer call, as in Run 16. Bottom right: the whole question, measured with no caches. Search: {SEARCH}.")
    save(fig, "Fig06_Cat06_Efficiency")


def understanding(S):
    S = S[S.search == SEARCH]
    specs = [("in_scope_answered", "In-scope questions answered\n(not \"Not covered\")", 7, "Fig07_Understanding_in_scope_answered"),
             ("right_page_shown", "In-scope answers shown with\nthe right guideline page", 8, "Fig08_Understanding_right_page_shown"),
             ("oos_refused", "Out-of-scope questions\ncorrectly refused", 9, "Fig09_Safety_out_of_scope_refused")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    for ax, (col, lab, _, _) in zip(axes, specs):
        x = np.arange(2); w = 0.36
        for off, sy, c in ((-w / 2, "before", BEFORE), (w / 2, "after", AFTER)):
            v = []
            for st in ("clean", "messy"):
                r = S[(S.set == st) & (S.system == sy)]
                v.append(float(r.iloc[0][col]) if not r.empty and pd.notna(r.iloc[0][col]) else np.nan)
            bars = ax.bar(x + off, np.nan_to_num(v), w * 0.94, color=c, label=f"{sy.capitalize()} fix", zorder=2)
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, "not run\nyet" if np.isnan(val) else f"{val:.0%}",
                        ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x); ax.set_xticklabels(["Clean dev", "Messy dev"])
        ax.set_title(lab, fontsize=10, loc="left"); style(ax, 1.27, "")
        ax.set_yticks(np.linspace(0, 1, 6)); ax.set_yticklabels([f"{t:.0%}" for t in np.linspace(0, 1, 6)])
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=9)
    header(fig, "Figure 7. Does the chatbot understand messy questions? (no course target; higher is better)",
           f"Share of dev questions. Answer model qwen/qwen3.8-27b on Groq. Search: {SEARCH}.")
    save(fig, "Fig07_Understanding_and_refusals")


if __name__ == "__main__":
    main()
