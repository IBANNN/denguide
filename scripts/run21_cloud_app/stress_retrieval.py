"""
Run 22 on the fresh held-out stress sets (Runs 17 to 19), retrieval stage, the cloud app flow:
restate every question with the app's answer model, one search with both wordings, the reranker,
Adaptive K. Test only: nothing here is tuned on these sets. Prints ids and numbers, never question text.

Relevance follows Run 20 (scripts/eval_cloud_pipeline_run20.py on branch run20): a piece counts when
it is on a gold page and from the gold source (DOH or India). Metrics use the pieces the app passes on
to the answer model (DOH and India pieces).

Usage: python stress_retrieval.py run [--reserve 6] [--max-new N]   (needs GROQ_API_KEY; cached replies are free)
       python stress_retrieval.py score
"""
import sys, json, argparse
from common import *
from groq_client import MeasuredGroq, DailyLimit, CacheMiss
from src.query_understanding import rewrite_question
from score import flags_metrics

SETS = {"stress_v3_taglish": "eval/stress/stress_questions_v3_taglish.csv",
        "stress_v2": "eval/stress/stress_questions_v2.csv",
        "stress_v1_1": "eval/stress/stress_questions_v1_1.csv"}


def relevant_piece(h, gold_pages, gold_source):
    return bool(hit_pages(h) & gold_pages) and (not gold_source or h["source_id"] == gold_source)


def run(a):
    rr = CachedReranker()
    rag = make_rag("keyword", reranker=rr)
    new = 0
    for name, path in SETS.items():
        out_path = WORK / f"{name}.jsonl"
        done = {json.loads(l)["id"] for l in open(out_path)} if out_path.exists() else set()
        for r in pd.read_csv(REPO / path).itertuples():
            if r.id in done:
                continue
            left = MeasuredGroq.remaining.get(APP_MODEL)
            if (left and int(left[0]) <= a.reserve) or new >= a.max_new:
                print(f"stopping: keep {a.reserve} requests for the live app (left {left}); new requests this run {new}")
                rr.save(); return
            llm = MeasuredGroq(APP_MODEL, family="llama", name="app")
            rw = rewrite_question(llm, r.question)
            if not llm.calls and llm.last_error is not None:
                if isinstance(llm.last_error, DailyLimit):
                    print("daily limit reached"); rr.save(); return
                print(f"{r.id}: no rewrite ({type(llm.last_error).__name__}); skipped"); continue
            new += sum(not c.get("cached") for c in llm.calls)
            hits = rag.retrieve(r.question, search_query=rw)
            used = rag.relevant(hits)
            gp = gold(r.gold_pages)
            gs = r.gold_source if isinstance(r.gold_source, str) else ""
            row = dict(id=r.id, set=name, type=r.type, in_scope=int(r.in_scope), gold_pages=r.gold_pages, gold_source=gs,
                       rewrite=rw,
                       used=[dict(chunk_id=h["chunk_id"], pages=h["pages"], source_id=h["source_id"], score=round(float(h["score"]), 4),
                                  relevant=relevant_piece(h, gp, gs)) for h in used],
                       top4_any_relevant=any(relevant_piece(h, gp, gs) for h in hits[:4]),
                       top_score=round(float(hits[0]["score"]), 4) if hits else None)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{r.id} | used {len(used)} | hit {any(x['relevant'] for x in row['used'])} | new {new} | left {MeasuredGroq.remaining.get(APP_MODEL)}", flush=True)
            rr.save()
    print("all stress sets done; new requests this run:", new)


def score():
    rows = [json.loads(l) for n in SETS for p in [WORK / f"{n}.jsonl"] if p.exists() for l in open(p)]
    if not rows:
        print("no stress rows yet"); return
    D = pd.DataFrame(rows)
    D["rel"] = D.used.apply(lambda u: [x["relevant"] for x in u])
    D["passed_gate"] = D.used.apply(bool)
    summary, by_type = [], []
    for name in SETS:
        g = D[D.set == name]
        if g.empty:
            continue
        n_total = len(pd.read_csv(REPO / SETS[name]))
        ins, oos = g[g.in_scope == 1], g[g.in_scope == 0]
        m = flags_metrics(list(ins["rel"]))
        summary.append(dict(set=name, done=f"{len(g)}/{n_total}", n_in=len(ins), n_oos=len(oos),
                            precision_at_k=m["precision_at_k"], hit_rate=m["recall_at_k"], f1_at_k=m["f1_at_k"], mrr=m["mrr"], avg_k=m["avg_k"],
                            in_scope_reaching_llm=ins.passed_gate.mean(), right_chunk_in_top4_ignoring_gate=ins.top4_any_relevant.mean(),
                            oos_stopped_at_gate=(~oos.passed_gate).mean() if len(oos) else None))
        for t, h in ins.groupby("type"):
            mt = flags_metrics(list(h["rel"]))
            by_type.append(dict(set=name, type=t, n=len(h), hit_rate=mt["recall_at_k"], precision_at_k=mt["precision_at_k"],
                                mrr=mt["mrr"], reaching_llm=h.passed_gate.mean()))
    (OUT / "tables").mkdir(exist_ok=True)
    S = pd.DataFrame(summary).round(3); T = pd.DataFrame(by_type).round(3)
    S.to_csv(OUT / "tables/stress_retrieval_summary.csv", index=False)
    T.to_csv(OUT / "tables/stress_retrieval_by_type.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False)); print(T.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--reserve", type=int, default=6, help="stop when this many Groq requests are left today")
    ap.add_argument("--max-new", type=int, default=999)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else score()
