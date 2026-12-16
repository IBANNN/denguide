"""
Whole-question app time with no caches: search + reranker (fresh OnnxReranker, no score cache),
plus the measured model times of that question's real Groq calls (rewrite and answer passes).
Usage: python bench_time.py answers_after_messy_keyword.jsonl THREADS [N]
"""
import sys, json, time
from common import *
rows = [json.loads(l) for l in open(WORK / sys.argv[1])]
threads = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else len(rows)
rr = new_reranker(threads=threads)
rag = make_rag("keyword", reranker=rr)
rag.retrieve("warm up question about dengue fluids")
out = []
for d in rows[:n]:
    t0 = time.perf_counter(); rag.retrieve(d["question"])
    if d["rewrite"]:
        rag.retrieve(d["question"], search_query=d["rewrite"])
    s = time.perf_counter() - t0
    out.append(dict(id=d["id"], set=d["set"], threads=threads, search_rerank_s=s, model_s=d["model_s_all"],
                    app_s=s + d["model_s_all"], rewritten=bool(d["rewrite"])))
    print(d["id"], round(s, 2), round(d["model_s_all"], 2), flush=True)
pd.DataFrame(out).to_csv(WORK / f"bench_{os.path.basename(sys.argv[1]).replace('.jsonl','')}_t{threads}.csv", index=False)
