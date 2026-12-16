"""Stage 1: first search and reranker on the question as typed. No model requests.
needs_rewrite records the Run 21 restate rule, so the Run 21 tables stay as they were."""
import json
from common import *

Q = load_questions()
rr = CachedReranker()
rows = []
for search in (["dense"] if dense_available() else []) + ["keyword"]:
    rag = make_rag(search, reranker=rr)
    for r in Q.itertuples():
        hits = rag.retrieve(r.question)
        g = gold(r.gold_pages)
        rows.append(dict(search=search, set=r.set, id=r.id, in_scope=r.in_scope,
                         top_ce=max(h["score"] for h in hits),
                         top_ce_doh=max((h["score"] for h in hits if h["source_role"] == "primary"), default=0.0),
                         # Run 21 rule (best piece of any source below 0.95); Run 22 restates every question
                         needs_rewrite=max(h["score"] for h in hits) < 0.95,
                         used=[(h["chunk_id"], h["pages"], h["source_role"], h["score"], is_relevant(h, g)) for h in rag.relevant(hits)]))
    rr.save(); save_emb()
    print(search, "done", flush=True)
json.dump(rows, open(WORK / "stage1.json", "w"))
print("rerank seconds per question (14 pairs):", round(sum(rr.seconds) / max(len(rr.seconds), 1), 2))
