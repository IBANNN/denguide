"""
2x2 Ablation Cell 4: 4-Docs (CPG + WHO SEARO + WPRO 2013 + TDR 2016) + BAAI/bge-reranker-v2-m3.
Reuses cached outputs/chroma_db_multisource/ and saves results to runs/Exp_Reranker_4docs/.
"""
import re
import shutil
import tempfile
import time
from collections import Counter
from pathlib import Path

import chromadb
import pandas as pd
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from sentence_transformers import CrossEncoder

from src.config import CONFIG, REPO_DIR
from src.evaluate import load_questions, retrieval_metrics
from src.index import get_embed_model, score_to_cosine

CHROMA_MULTI_SRC = REPO_DIR / "outputs" / "chroma_db_multisource"
DEV_CSV = REPO_DIR / "eval" / "dev" / "dev_questions.csv"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"
OUT_DIR = REPO_DIR / "runs" / "Exp_Reranker_4docs"

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 10


def parse_pages(val):
    return {
        p.strip().lower()
        for p in re.split(r"[,;\s|]+", str(val or ""))
        if p.strip() and p.strip().lower() != "nan"
    }


def run_split(index, reranker, questions, split_name):
    retriever = index.as_retriever(similarity_top_k=CANDIDATE_K)
    rows = []
    t0 = time.perf_counter()
    total = len(questions)

    for idx, q in enumerate(questions.itertuples(), 1):
        results = retriever.retrieve(q.question)
        gold = parse_pages(q.gold_pages)

        cands = []
        for r in results:
            meta = r.node.metadata or {}
            src = meta.get("source_doc", "DOH_CPG_2023")
            pages = parse_pages(meta.get("pages", ""))
            cands.append({
                "text": r.node.get_content(),
                "source_doc": src,
                "pages": meta.get("pages", ""),
                "dense_score": round(score_to_cosine(r.score), 4),
                "is_rel": (src == "DOH_CPG_2023") and bool(gold & pages),
            })

        ce_scores = reranker.predict([(q.question, c["text"]) for c in cands])
        for c, s in zip(cands, ce_scores):
            c["ce_score"] = round(float(s), 4)

        reranked = sorted(cands, key=lambda x: x["ce_score"], reverse=True)
        rows.append({
            "id": q.id,
            "type": q.type,
            "in_scope": int(q.in_scope),
            "question": q.question[:70],
            "dense_top_score": cands[0]["dense_score"] if cands else -1.0,
            "ce_top_score": reranked[0]["ce_score"] if reranked else -99.0,
            "ce_top_source": reranked[0]["source_doc"] if reranked else "",
            "dense_flags": [c["is_rel"] for c in cands],
            "ce_flags": [c["is_rel"] for c in reranked],
            "ce_sources_top4": " | ".join(c["source_doc"] for c in reranked[:4]),
            "ce_pages_top4": " | ".join(c["pages"] for c in reranked[:4]),
        })
        if idx % 10 == 0 or idx == total:
            print(f"  [{split_name}] {idx}/{total} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    elapsed = time.perf_counter() - t0
    print(f"[{split_name}] Finished {total} questions in {elapsed:.1f}s ({elapsed/total:.2f}s/q)", flush=True)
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


def source_pct_top4(df):
    cnt = Counter()
    for s in df["ce_sources_top4"]:
        for tok in str(s).split(" | "):
            if tok:
                cnt[tok] += 1
    tot = sum(cnt.values()) or 1
    return {k: round(100 * cnt[k] / tot, 1) for k in ["DOH_CPG_2023", "WHO_SEARO_1999", "WHO_WPRO_2013", "WHO_TDR_2016"]}


def tune_ce_cutoff_on_dev(dev_df):
    scores = sorted(set(dev_df["ce_top_score"].tolist()))
    mids = [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    best_t, best_key = 0.0, (-1.0, -1)
    for t in mids:
        in_ok = int(((dev_df["in_scope"] == 1) & (dev_df["ce_top_score"] >= t)).sum())
        oos_ok = int(((dev_df["in_scope"] == 0) & (dev_df["ce_top_score"] < t)).sum())
        acc = (in_ok + oos_ok) / len(dev_df)
        key = (acc, in_ok, t)
        if key > best_key:
            best_key = key
            best_t = round(t, 4)
    return best_t


def eval_gate(df, score_col, cutoff):
    in_df = df[df["in_scope"] == 1]
    oos_df = df[df["in_scope"] == 0]
    in_ok = int((in_df[score_col] >= cutoff).sum())
    oos_ok = int((oos_df[score_col] < cutoff).sum())
    acc = round((in_ok + oos_ok) / len(df), 3)
    return acc, f"{in_ok}/{len(in_df)}", f"{oos_ok}/{len(oos_df)}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    embed_model = get_embed_model(device="cpu")
    print(f"Loading cached CrossEncoder: {RERANKER_MODEL} (CPU) ...", flush=True)
    reranker = CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        multi_copy = Path(tmp) / "chroma_db_multisource"
        shutil.copytree(CHROMA_MULTI_SRC, multi_copy)
        client = chromadb.PersistentClient(path=str(multi_copy))
        col = client.get_collection("denguide_multisource")
        index = VectorStoreIndex.from_vector_store(
            ChromaVectorStore(chroma_collection=col), embed_model=embed_model
        )

        dev_df = run_split(index, reranker, load_questions(DEV_CSV), "dev_40")
        dev_df.to_csv(OUT_DIR / "dev_40_4docs_reranked.csv", index=False)

        unseen_df = None
        if UNSEEN_CSV.exists():
            unseen_df = run_split(index, reranker, load_questions(UNSEEN_CSV), "unseen_50")
            unseen_df.to_csv(OUT_DIR / "unseen_50_4docs_reranked.csv", index=False)

    rows = []
    for split_name, df in [("dev_40", dev_df), ("unseen_50", unseen_df)]:
        if df is None:
            continue
        for k in [1, 2, 3, 4]:
            rows.append(metrics_at_k(df, "ce_flags", k, f"{split_name} | 4-Docs + Reranker"))

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "retrieval_comparison.csv", index=False)
    print("\n=== 4-DOCS + RERANKER RETRIEVAL METRICS ===")
    print(res_df.to_string(index=False))

    best_t = tune_ce_cutoff_on_dev(dev_df)
    gate_rows = []
    for split_name, df in [("dev_40", dev_df), ("unseen_50", unseen_df)]:
        if df is None:
            continue
        acc, in_ok, oos_ok = eval_gate(df, "ce_top_score", best_t)
        src_pct = source_pct_top4(df)
        gate_rows.append({
            "split": split_name,
            "cutoff_dev_tuned": best_t,
            "gate_acc": acc,
            "in_scope_passed": in_ok,
            "oos_refused": oos_ok,
            **{f"pct_{k}": v for k, v in src_pct.items()},
        })
        leaks = df[(df["in_scope"] == 0) & (df["ce_top_score"] >= best_t)]
        if not leaks.empty:
            print(f"\n[{split_name}] OOS false passes (>= {best_t}):")
            for r in leaks.itertuples():
                print(f"  {r.id} (ce={r.ce_top_score}, top={r.ce_top_source}): {r.question}")

    gate_df = pd.DataFrame(gate_rows)
    gate_df.to_csv(OUT_DIR / "gate_and_sources.csv", index=False)
    print("\n=== 4-DOCS + RERANKER GATE & TOP-4 SOURCE BREAKDOWN ===")
    print(gate_df.to_string(index=False))
    print(f"\nSaved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
