"""
Build isolated 2-document Chroma index (151 DOH CPG 2023 + 36 cleaned India NCVBDC 2023 = 187 chunks)
and compare dense BGE-M3 retrieval + OOS gate against DOH-only on Dev (40) and Unseen (50).
"""
import json, re, shutil, tempfile
from collections import Counter
from pathlib import Path
import chromadb
import pandas as pd
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import CONFIG, REPO_DIR
from src.evaluate import load_questions, retrieval_metrics
from src.index import chunks_to_nodes, get_embed_model, score_to_cosine
from src.ingest import load_jsonl, save_jsonl
from src.ingest_supporting import extract_ncvbdc_paragraphs, make_ncvbdc_chunks

DOH_CHUNKS_PATH = REPO_DIR / "outputs" / "data" / "processed" / "chunks.jsonl"
CHROMA_2DOCS = REPO_DIR / "outputs" / "chroma_db_2docs"
OUT_DIR = REPO_DIR / "runs" / "Exp_2Docs_DOH_NCVBDC"
DEV_CSV = REPO_DIR / "eval" / "dev" / "dev_questions.csv"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"


def parse_pages(val):
    return {p.strip().lower() for p in re.split(r"[,;\s|]+", str(val or "")) if p.strip() and p.strip().lower() != "nan"}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doh_chunks = load_jsonl(DOH_CHUNKS_PATH)
    for c in doh_chunks:
        c["source_doc"] = "DOH CPG 2023"
    ncvbdc_chunks = make_ncvbdc_chunks(extract_ncvbdc_paragraphs())
    all_chunks = doh_chunks + ncvbdc_chunks
    save_jsonl(all_chunks, OUT_DIR / "chunks_2docs.jsonl")
    print(f"Combined chunks: {len(all_chunks)} (DOH={len(doh_chunks)}, NCVBDC={len(ncvbdc_chunks)})")

    embed_model = get_embed_model(device="cpu")
    CHROMA_2DOCS.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_2DOCS))
    col_name = "denguide_2docs"
    if col_name in [c.name for c in client.list_collections()]:
        col = client.get_collection(col_name)
        if col.count() != len(all_chunks):
            client.delete_collection(col_name)
            col = client.create_collection(col_name, configuration={"hnsw": {"space": "cosine"}})
    else:
        col = client.create_collection(col_name, configuration={"hnsw": {"space": "cosine"}})

    if col.count() == len(all_chunks):
        print(f"Reusing cached 2-doc index ({col.count()} vectors)")
        index = VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=col), embed_model=embed_model)
    else:
        storage = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=col))
        index = VectorStoreIndex(chunks_to_nodes(all_chunks), storage_context=storage, embed_model=embed_model, show_progress=True)

    retriever = index.as_retriever(similarity_top_k=4)
    summary = []
    for name, path in [("dev_40", DEV_CSV), ("unseen_50", UNSEEN_CSV)]:
        if not path.exists():
            continue
        qs = load_questions(path)
        rows, src_cnt, leaks = [], Counter(), []
        for q in qs.itertuples():
            res = retriever.retrieve(q.question)
            gold = parse_pages(q.gold_pages)
            hits = []
            for r in res:
                m = r.node.metadata or {}
                src = m.get("source_doc", "DOH CPG 2023")
                sc = round(score_to_cosine(r.score), 4)
                is_rel = (src == "DOH CPG 2023") and bool(gold & parse_pages(m.get("pages", "")))
                hits.append((src, m.get("pages", ""), sc, is_rel))
                src_cnt[src] += 1
            top_sc = hits[0][2] if hits else -1.0
            passed = top_sc >= 0.61
            if q.in_scope == 0 and passed:
                leaks.append((q.id, top_sc, hits[0][0], q.question[:60]))
            rows.append({
                "id": q.id, "in_scope": int(q.in_scope), "top_score": top_sc,
                "passed_gate": int(passed),
                "sources": " | ".join(h[0] for h in hits),
                "relevant_flags": [h[3] for h in hits],
            })
        df = pd.DataFrame(rows)
        df.to_csv(OUT_DIR / f"{name}_2docs_dense.csv", index=False)
        rm = retrieval_metrics(df)
        in_ok = int(((df["in_scope"] == 1) & (df["passed_gate"] == 1)).sum())
        oos_ok = int(((df["in_scope"] == 0) & (df["passed_gate"] == 0)).sum())
        tot = sum(src_cnt.values()) or 1
        summary.append({
            "split": name, **rm,
            "gate_acc@0.61": round((in_ok + oos_ok) / len(df), 3),
            "in_scope_passed": f"{in_ok}/{(df.in_scope==1).sum()}",
            "oos_refused": f"{oos_ok}/{(df.in_scope==0).sum()}",
            "pct_DOH": round(100 * src_cnt["DOH CPG 2023"] / tot, 1),
            "pct_NCVBDC": round(100 * src_cnt["India NCVBDC 2023"] / tot, 1),
        })
        if leaks:
            print(f"\n[{name}] OOS >= 0.61:", leaks)

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT_DIR / "summary_2docs_dense.csv", index=False)
    print("\n=== 2-DOCS (DOH 151 + CLEANED NCVBDC 36) DENSE CHECK ===")
    print(sdf.to_string(index=False))


if __name__ == "__main__":
    main()
