"""
Runs dev questions through the app flow, before and after the fix, with real Groq replies.

before = the deployed app at 5789b1d: one search, top 2 pieces, score gate 0.61, prompt v3.5.
after  = this fix: restate the question -> one search with both wordings -> reranker -> Adaptive K,
         prompt v3.6, DOH-first answer with India pieces used alone only if DOH does not answer.

Usage: python run_app.py SYSTEM SET SEARCH [--max-new N] [--retrieval-only]
Needs GROQ_API_KEY. Every reply is cached in work/groq_replies.jsonl, so a rerun spends no requests.
"""
import sys, json, time, argparse
from common import *
from groq_client import MeasuredGroq, DailyLimit, CacheMiss
from src.query_understanding import rewrite_question
base = load_baseline()

ap = argparse.ArgumentParser()
ap.add_argument("system", choices=["before", "after"])
ap.add_argument("set", choices=["clean", "messy"])
ap.add_argument("search", choices=["keyword", "dense"])
ap.add_argument("--max-new", type=int, default=999, help="stop after this many new (uncached) requests")
ap.add_argument("--ids", default="")
ap.add_argument("--retrieval-only", action="store_true", help="rewrite when needed, search, no answers (Cat 01)")
ap.add_argument("--cache-only", action="store_true", help="use cached replies only; stop at the first question without one")
a = ap.parse_args()

Q = load_questions()
Q = Q[Q.set == a.set]
if a.ids:
    Q = Q[Q.id.isin(a.ids.split(","))]
rr = CachedReranker() if a.system == "after" else None
MeasuredGroq.cache_only = a.cache_only


def new_requests():
    return sum(not c.get("cached") for c in llm_all)


llm_all = []
rows = []
missing = []
out_path = WORK / f"{'retrieval' if a.retrieval_only else 'answers'}_{a.system}_{a.set}_{a.search}.jsonl"
done = {}
if out_path.exists():
    for line in open(out_path):
        d = json.loads(line); done[d["id"]] = d

for r in Q.itertuples():
    if r.id in done:
        continue
    llm = MeasuredGroq(APP_MODEL, family="llama", name="Llama 3.3 70B (app label)")
    t0 = time.perf_counter()
    rewrite, rr_secs, first_top = None, 0.0, None
    try:
        if a.system == "before":
            rag = base.CloudDenguideRAG(C, V, token=None)
            if a.search == "dense":
                rag._embed_query = embed_query
            else:
                rag._embed_query = lambda t: (_ for _ in ()).throw(RuntimeError("HF 402"))
            t_r = time.perf_counter(); hits = rag.retrieve(r.question); used = rag.relevant(hits)
            retr_s = time.perf_counter() - t_r
            mode = "dense" if a.search == "dense" else "keyword"
        else:
            # the app flow (app.py): restate first, then one search with both wordings;
            # with rewrite_skip_score set, a first search decides whether to restate
            rag = make_rag(a.search, reranker=rr)
            hits, first_top, retr_s, restate = None, None, 0.0, True
            if CONFIG.get("rewrite_skip_score") is not None:
                t_r = time.perf_counter(); hits = rag.retrieve(r.question); retr_s = time.perf_counter() - t_r
                first_top = max(h["score"] for h in hits)
                restate = rag.needs_rewrite(hits)
            if restate:
                n0 = len(llm.calls)
                rewrite = rewrite_question(llm, r.question)
                if len(llm.calls) == n0 and llm.last_error is not None:
                    # rewrite_question falls back silently (the app's design); an evaluation row
                    # without the rewrite would not be the app flow, so stop or skip instead
                    raise llm.last_error
            if hits is None or rewrite:
                t_r = time.perf_counter(); hits = rag.retrieve(r.question, search_query=rewrite); retr_s += time.perf_counter() - t_r
            used = rag.relevant(hits)
            mode = rag.last_mode
        rag.llm = llm
        n_rw = len(llm.calls)
        if a.retrieval_only:
            answer, shown = None, used
        elif used:
            answer = "".join(rag.stream_answer(r.question, used))
            shown = getattr(rag, "last_used", None) or used
        else:
            answer, shown = cr.REFUSAL, []
    except DailyLimit as e:
        print("DAILY LIMIT reached:", str(e)[:160]); break
    except CacheMiss:
        missing.append(r.id)
        print(f"{r.id}: no cached reply (cache-only mode, or no GROQ_API_KEY); skipped", flush=True)
        if rr: rr.save()
        continue
    wall = time.perf_counter() - t0
    llm_all += llm.calls
    ans_calls = llm.calls[n_rw:]
    rw_calls = llm.calls[:n_rw]
    g = gold(r.gold_pages)
    last = ans_calls[-1] if ans_calls else None
    row = dict(
        id=r.id, set=r.set, system=a.system, search=mode, model=APP_MODEL, style=getattr(r, "style", "clean"),
        source_id=getattr(r, "source_id", r.id), in_scope=int(r.in_scope), question=r.question,
        reference_answer=r.reference_answer, gold_pages=r.gold_pages, rewrite=rewrite,
        first_top_score=None if first_top is None else round(float(first_top), 4),
        answer=answer, passed_gate=bool(used), n_answer_calls=len(ans_calls), n_rewrite_calls=len(rw_calls),
        used=[dict(chunk_id=h["chunk_id"], pages=h["pages"], source_id=h["source_id"], source_role=h["source_role"],
                   score=round(float(h["score"]), 4), relevant=is_relevant(h, g), text=h["text"]) for h in used],
        shown=[dict(chunk_id=h["chunk_id"], pages=h["pages"], source_id=h["source_id"], source_role=h["source_role"],
                    relevant=is_relevant(h, g), text=h["text"]) for h in shown],
        # Run 16 definitions, on the call whose text is shown: latency, TTFT, output tok / latency
        latency_s=last["latency_s"] if last else None, ttft_s=last["ttft_s"] if last else None,
        input_tokens=sum(c["input_tokens"] or 0 for c in ans_calls) or None,
        output_tokens=last["output_tokens"] if last else None,
        gen_tok_per_s=(last["output_tokens"] / last["latency_s"]) if last and last["output_tokens"] else None,
        # whole question: every model call (rewrite + answer passes) and all tokens
        model_s_all=sum(c["latency_s"] for c in llm.calls),
        tokens_all=sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in llm.calls),
        retrieval_s=round(retr_s, 3),
        wall_s_excl_waits=round(wall - sum(c.get("waited_s", 0) for c in llm.calls if not c.get("cached")), 3),
        any_cached=any(c.get("cached") for c in llm.calls),
    )
    with open(out_path, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(r.id, "| gate", row["passed_gate"], "| rw", bool(rewrite), "| calls", len(llm.calls), "| new", new_requests(),
          "| left", MeasuredGroq.remaining.get(APP_MODEL), flush=True)
    if rr: rr.save()
    save_emb()
    if new_requests() >= a.max_new:
        print("stopping: request budget for this run used"); break
if missing:
    print(f"{len(missing)} question(s) without a cached reply:", ",".join(missing))
