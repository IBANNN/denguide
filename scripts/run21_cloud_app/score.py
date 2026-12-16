"""
Cloud app scoring (Runs 21 and 22): Cat 01 retrieval, Cat 02 ROUGE, Cat 06 efficiency, refusal checks.
Reads work/answers_*.jsonl and work/retrieval_*.jsonl from run_app.py. Writes OUT/tables.
"""
import sys, json, glob, re
from common import *
base = load_baseline()
from src.metrics_rubric import strip_citations, RUBRIC_TARGETS
from src.cloud_rag import is_refusal_text

os.makedirs(f"{OUT}/tables", exist_ok=True)
Q = load_questions()
SETS = ["clean", "messy"]


def flags_metrics(flag_lists):
    P = [sum(f) / len(f) if f else 0.0 for f in flag_lists]
    H = [1.0 if any(f) else 0.0 for f in flag_lists]
    F = [2 * p * h / (p + h) if (p + h) else 0.0 for p, h in zip(P, H)]
    M = [next((1 / (i + 1) for i, x in enumerate(f) if x), 0.0) for f in flag_lists]
    return dict(precision_at_k=np.mean(P), recall_at_k=np.mean(H), f1_at_k=np.mean(F), mrr=np.mean(M),
                avg_k=np.mean([len(f) for f in flag_lists]), n=len(flag_lists))


def load_answers():
    rows = []
    for p in sorted(glob.glob(f"{WORK}/answers_*.jsonl")):
        for line in open(p):
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Cat 01 before (no model needed)
def before_retrieval():
    out = []
    for search in ["keyword"] + (["dense"] if dense_available() else []):
        rag = base.CloudDenguideRAG(C, V, token=None)
        if search == "dense":
            rag._embed_query = embed_query
        else:
            rag._embed_query = lambda t: (_ for _ in ()).throw(RuntimeError("no dense"))
        for r in Q.itertuples():
            used = rag.relevant(rag.retrieve(r.question))
            g = gold(r.gold_pages)
            out.append(dict(system="before", search=search, set=r.set, id=r.id, in_scope=r.in_scope,
                            flags=[is_relevant(h, g) for h in used]))
    return pd.DataFrame(out)


def near(pieces, gold_pages, span=2):
    """Diagnostic only: a DOH piece within 2 pages of a gold page (same guideline section)."""
    g = [int(p) for p in gold(gold_pages) if p.isdigit()]
    for h in pieces:
        if h["source_role"] != "primary":
            continue
        for p in hit_pages(h):
            if p.isdigit() and any(abs(int(p) - x) <= span for x in g):
                return True
    return False


def outcome(row):
    a = str(row["answer"] or "").strip()
    if not a:
        return "empty"
    if is_refusal_text(a):
        return "not covered"
    if a.lower().lstrip('"').startswith("not covered by the"):
        return "India fallback (labeled)"
    return "answered"


def bench(system, st, srch, g):
    """Whole-question app time with no caches (bench_time.py). Before: no reranker, so search + model time."""
    out = {}
    for t in (4, 2):
        if system == "before":
            v = (g.retrieval_s + g.model_s_all)
            out[f"bench_app_s_t{t}"], out[f"bench_app_s_t{t}_max"], out[f"bench_n_t{t}"] = v.mean(), v.max(), len(v)
            continue
        p = f"{WORK}/bench_answers_{system}_{st}_{srch}_t{t}.csv"
        if os.path.exists(p):
            b = pd.read_csv(p)
            out[f"bench_app_s_t{t}"], out[f"bench_app_s_t{t}_max"], out[f"bench_n_t{t}"] = b.app_s.mean(), b.app_s.max(), len(b)
            out[f"bench_rerank_s_t{t}"] = b.search_rerank_s.mean()
    return out


def main():
    A = load_answers()
    rb = before_retrieval()
    ret_rows = []
    for (s, st, srch), g in rb[rb.in_scope == 1].groupby(["system", "set", "search"]):
        ret_rows.append(dict(system=s, set=st, search=srch, source="no model (offline)", **flags_metrics(list(g["flags"]))))
    # after: the app flow with real Groq rewrites (retrieval_after_*.jsonl; DOH pieces the answer model sees)
    RA = pd.DataFrame([json.loads(l) for p in sorted(glob.glob(f"{WORK}/retrieval_after_*.jsonl")) for l in open(p)])
    if not RA.empty:
        RA["flags"] = RA.used.apply(lambda u: [h["relevant"] for h in u if h["source_role"] == "primary"])
        for (s, st, srch), g in RA[RA.in_scope == 1].groupby(["system", "set", "search"]):
            ret_rows.append(dict(system=s, set=st, search=srch, source="app flow with real rewrites",
                                 rewritten=g.rewrite.notna().mean(), **flags_metrics(list(g["flags"]))))
        RA.drop(columns=["used", "shown"]).assign(flags=RA["flags"].astype(str)).to_csv(f"{OUT}/tables/cat01_per_query_after.csv", index=False)
    R = pd.DataFrame(ret_rows)
    R.to_csv(f"{OUT}/tables/cat01_retrieval.csv", index=False)
    print(R.round(3).to_string())
    if A.empty:
        return
    # ---------------------------------------------------------------- outcomes
    A["outcome"] = A.apply(outcome, axis=1)
    A["right_page_shown"] = A.shown.apply(lambda s: any(h["relevant"] for h in s))
    A["near_page_shown"] = [near(sh, r) for sh, r in zip(A.shown, A.gold_pages)]
    A["wrong_refusal"] = (A.in_scope == 1) & (A.outcome == "not covered")
    # out of scope: the user is told "Not covered by the DOH CPG" (plain, or with labeled India guidance)
    A["correct_refusal"] = (A.in_scope == 0) & A.outcome.isin(["not covered", "India fallback (labeled)"])
    A["india_fallback"] = A.outcome == "India fallback (labeled)"
    # ---------------------------------------------------------------- Cat 02 ROUGE (all rows, citations stripped, as Run 16)
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    for k in ("rouge1", "rouge2", "rougeL"):
        A[f"{k}_f1"] = [sc.score(str(ref), strip_citations(ans))[k].fmeasure for ref, ans in zip(A.reference_answer, A.answer)]
    A["refused"] = A.outcome == "not covered"
    A["total_tokens"] = A.input_tokens.fillna(0) + A.output_tokens.fillna(0)
    A.drop(columns=["used", "shown"]).to_csv(f"{OUT}/tables/per_query_answers.csv", index=False)
    A.to_json(f"{OUT}/tables/per_query_answers_with_contexts.jsonl", orient="records", lines=True)
    summ = []
    for (s, st, srch), g in A.groupby(["system", "set", "search"]):
        ins, oos = g[g.in_scope == 1], g[g.in_scope == 0]
        ans = g[~g.refused & g.latency_s.notna()]
        summ.append(dict(
            system=s, set=st, search=srch, n=len(g), n_in_scope=len(ins), n_oos=len(oos),
            in_scope_answered=(~ins.refused).mean(), wrongly_not_covered=ins.wrong_refusal.mean(),
            right_page_shown=ins.right_page_shown.mean(), near_page_shown=ins.near_page_shown.mean(), oos_refused=oos.correct_refusal.mean() if len(oos) else np.nan,
            rewritten=g.rewrite.notna().mean(), india_fallback=g.india_fallback.mean(),
            oos_plain_refusal=(oos.outcome == "not covered").mean() if len(oos) else np.nan,
            rouge1_f1=g.rouge1_f1.mean(), rouge2_f1=g.rouge2_f1.mean(), rougeL_f1=g.rougeL_f1.mean(),
            rouge1_f1_in_scope=ins.rouge1_f1.mean(), rougeL_f1_in_scope=ins.rougeL_f1.mean(),
            latency_s_mean=ans.latency_s.mean(), ttft_s_mean=ans.ttft_s.mean(), gen_tok_per_s_mean=ans.gen_tok_per_s.mean(),
            input_tokens_mean=ans.input_tokens.mean(), output_tokens_mean=ans.output_tokens.mean(),
            total_tokens_mean=ans.total_tokens.mean(), tokens_all_calls_mean=g.tokens_all.mean(),
            model_calls_per_question=(g.n_answer_calls + g.n_rewrite_calls).mean(),
            retrieval_s_mean=g.retrieval_s.mean(), app_wall_s_mean=g.wall_s_excl_waits.mean(),
            app_wall_s_p90=g.wall_s_excl_waits.quantile(0.9),
            **bench(s, st, srch, g),
        ))
    S = pd.DataFrame(summ)
    st = A[(A.set == "messy") & (A.in_scope == 1)].groupby(["system", "search", "style"]).agg(
        n=("id", "size"), in_scope_answered=("refused", lambda x: 1 - x.mean()), right_page_shown=("right_page_shown", "mean"),
        rewritten=("rewrite", lambda x: x.notna().mean())).reset_index()
    st.to_csv(f"{OUT}/tables/messy_by_style.csv", index=False)
    s1 = pd.DataFrame(json.load(open(f"{WORK}/stage1.json")))
    s1.drop(columns=["used"]).to_csv(f"{OUT}/tables/stage1_first_search_reranker.csv", index=False)
    S.to_csv(f"{OUT}/tables/answers_summary.csv", index=False)
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    main()
