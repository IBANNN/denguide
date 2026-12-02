"""
Isolated Cross-Encoder Reranker Ablation on DOH CPG 2023:
Compares BGE-M3 Dense-Only vs. BGE-M3 (Top-10) -> BAAI/bge-reranker-v2-m3 (Top-K).
Tunes reranker cutoff strictly on Dev (40) and applies it frozen to Unseen (50).
"""
import re
import shutil
import tempfile
import time
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from sentence_transformers import CrossEncoder

from src.config import CONFIG, REPO_DIR
from src.evaluate import load_questions, retrieval_metrics
from src.index import get_embed_model, score_to_cosine

CHROMA_DOH_SRC = REPO_DIR / "outputs" / "chroma_db"
DEV_CSV = REPO_DIR / "eval" / "dev" / "dev_questions.csv"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"
OUT_DIR = REPO_DIR / "runs" / "Exp_Reranker_BGE_M3"

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 10


def parse_pages(val):
    return {
        p.strip().lower()
        for p in re.split(r"[,;\s|]+", str(val or ""))
        if p.strip() and p.strip().lower() != "nan"
    }


def run_split(index, reranker, questions, split_name):
    """Retrieve Top-10 with BGE-M3, then rerank all 10 with CrossEncoder."""
    retriever = index.as_retriever(similarity_top_k=CANDIDATE_K)
    rows = []
    t0 = time.perf_counter()

    for q in questions.itertuples():
        results = retriever.retrieve(q.question)
        gold = parse_pages(q.gold_pages)

        cands = []
        for r in results:
            meta = r.node.metadata or {}
            pages = parse_pages(meta.get("pages", ""))
            cands.append({
                "text": r.node.get_content(),
                "pages": meta.get("pages", ""),
                "dense_score": round(score_to_cosine(r.score), 4),
                "is_rel": bool(gold & pages),
            })

        pairs = [(q.question, c["text"]) for c in cands]
        ce_scores = reranker.predict(pairs)
        for c, s in zip(cands, ce_scores):
            c["ce_score"] = round(float(s), 4)

        reranked = sorted(cands, key=lambda x: x["ce_score"], reverse=True)
        rows.append({
            "id": q.id,
            "type": q.type,
            "in_scope": int(q.in_scope),
            "dense_top_score": cands[0]["dense_score"] if cands else -1.0,
            "ce_top_score": reranked[0]["ce_score"] if reranked else -99.0,
            "dense_flags": [c["is_rel"] for c in cands],
            "ce_flags": [c["is_rel"] for c in reranked],
            "dense_pages": " | ".join(c["pages"] for c in cands[:4]),
            "ce_pages": " | ".join(c["pages"] for c in reranked[:4]),
        })

    elapsed = time.perf_counter() - t0
    print(f"[{split_name}] Processed {len(rows)} questions in {elapsed:.1f}s ({elapsed/len(rows):.2f}s/q)")
    return pd.DataFrame(rows)


def metrics_at_k(df, flag_col, k, label):
    tmp = df[["in_scope"]].copy()
    tmp["relevant_flags"] = df[flag_col].apply(lambda f: f[:k])
    m = retrieval_metrics(tmp)
    return {
        "config": label,
        "K": k,
        "precision@K": m[f"precision@{k}"],
        "recall@K": m[f"recall@{k}"],
        "mrr": m["mrr"],
        "ndcg@K": m[f"ndcg@{k}"],
    }


def eval_gate(df, score_col, cutoff):
    in_df = df[df["in_scope"] == 1]
    oos_df = df[df["in_scope"] == 0]
    in_ok = int((in_df[score_col] >= cutoff).sum())
    oos_ok = int((oos_df[score_col] < cutoff).sum())
    acc = round((in_ok + oos_ok) / len(df), 3)
    return acc, f"{in_ok}/{len(in_df)}", f"{oos_ok}/{len(oos_df)}"


def tune_ce_cutoff_on_dev(dev_df):
    """Pick the reranker score cutoff on Dev (40) that maximizes gate accuracy."""
    scores = sorted(set(dev_df["ce_top_score"].tolist()))
    mids = [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    best_t, best_key = 0.0, (-1.0, -1)
    for t in mids:
        in_ok = int(((dev_df["in_scope"] == 1) & (dev_df["ce_top_score"] >= t)).sum())
        oos_ok = int(((dev_df["in_scope"] == 0) & (dev_df["ce_top_score"] < t)).sum())
        acc = (in_ok + oos_ok) / len(dev_df)
        # Tie-break by higher in-scope pass count, then safer (higher) cutoff
        key = (acc, in_ok, t)
        if key > best_key:
            best_key = key
            best_t = round(t, 4)
    return best_t


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    embed_model = get_embed_model(device="cpu")
    print(f"Loading CrossEncoder: {RERANKER_MODEL} (CPU) ...")
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        doh_copy = Path(tmp) / "chroma_db"
        shutil.copytree(CHROMA_DOH_SRC, doh_copy)
        client = chromadb.PersistentClient(path=str(doh_copy))
        col = client.get_collection(CONFIG["collection"])
        index = VectorStoreIndex.from_vector_store(
            ChromaVectorStore(chroma_collection=col), embed_model=embed_model
        )

        dev_qs = load_questions(DEV_CSV)
        dev_df = run_split(index, reranker, dev_qs, "dev_40")
        dev_df.to_csv(OUT_DIR / "dev_40_reranked.csv", index=False)

        unseen_df = None
        if UNSEEN_CSV.exists():
            unseen_qs = load_questions(UNSEEN_CSV)
            unseen_df = run_split(index, reranker, unseen_qs, "unseen_50")
            unseen_df.to_csv(OUT_DIR / "unseen_50_reranked.csv", index=False)

    # 1. Retrieval ranking comparison
    summary_rows = []
    for split_name, df in [("dev_40", dev_df), ("unseen_50", unseen_df)]:
        if df is None:
            continue
        for k in [2, 3, 4]:
            summary_rows.append(metrics_at_k(df, "dense_flags", k, f"{split_name} | Dense BGE-M3"))
        for k in [1, 2, 3, 4]:
            summary_rows.append(metrics_at_k(df, "ce_flags", k, f"{split_name} | BGE-M3(10)->Reranker"))

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUT_DIR / "retrieval_comparison.csv", index=False)
    print("\n=== RETRIEVAL RANKING COMPARISON (Dense vs. Retrieve-10 -> Rerank) ===")
    print(sum_df.to_string(index=False))

    # 2. Gate comparison (tune cutoff strictly on Dev, apply frozen to Unseen)
    best_ce_t = tune_ce_cutoff_on_dev(dev_df)
    dense_t = CONFIG.get("score_cutoff", 0.61)
    gate_rows = []
    for split_name, df in [("dev_40", dev_df), ("unseen_50", unseen_df)]:
        if df is None:
            continue
        acc_d, in_d, oos_d = eval_gate(df, "dense_top_score", dense_t)
        acc_c, in_c, oos_c = eval_gate(df, "ce_top_score", best_ce_t)
        gate_rows.append({
            "split": split_name, "method": f"Dense cosine >= {dense_t}",
            "gate_acc": acc_d, "in_scope_passed": in_d, "oos_refused": oos_d,
        })
        gate_rows.append({
            "split": split_name, "method": f"Reranker >= {best_ce_t} (Dev-tuned)",
            "gate_acc": acc_c, "in_scope_passed": in_c, "oos_refused": oos_c,
        })

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(OUT_DIR / "gate_comparison.csv", index=False)
    print("\n=== OOS / IN-SCOPE GATE COMPARISON (Dev-Tuned Cutoff Applied Frozen to Unseen) ===")
    print(gate_df.to_string(index=False))
    print(f"\nSaved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
