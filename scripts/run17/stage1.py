"""Stage 1: first search and reranker on the question as typed. No model requests."""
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
                         top_ce=max(h["score"] for h in hits), needs_rewrite=rag.needs_rewrite(hits),
                         used=[(h["chunk_id"], h["pages"], h["source_role"], h["score"], is_relevant(h, g)) for h in rag.relevant(hits)]))
    rr.save(); save_emb()
    print(search, "done", flush=True)
json.dump(rows, open(WORK / "stage1.json", "w"))
print("rerank seconds per question (14 pairs):", round(sum(rr.seconds) / max(len(rr.seconds), 1), 2))
