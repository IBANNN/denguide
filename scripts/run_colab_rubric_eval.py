"""
Colab A100 Runner for Run 09 (All 6 Rubric Categories on 50 Unseen DOH CPG 2023 Queries):
  - Stage 1: Evaluate BGE-M3(10) -> BAAI/bge-reranker-v2-m3 (K=2, cutoff=0.5917) ONCE on GPU.
  - Stage 2: Generate 50 answers for Qwen3-8B, then 50 answers for Gemma 4 31B-IT (with Cat 06 metrics).
  - Stage 3: Score Cat 02 (ROUGE), Cat 03 (BERTScore + Cosine), Cat 04 (RAGAS), Cat 05 (LLM-as-a-Judge).
  - Saves all per-query CSVs and rubric_summary.csv to runs/Run09_Final_rubric-eval/.

Fallback CLI flags:
  --gemma-model google/gemma-4-26B-A4B-it
  --judge-model gemini-4-argon
  --skip-gen        (reuse saved generation CSVs and re-run scoring only)
"""
import argparse
import gc
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import chromadb
import pandas as pd
import torch
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import CONFIG, REPO_DIR
from src.evaluate import (
    _gold,
    _hit_pages,
    _sorted_pages,
    cited_pages,
    load_questions,
    retrieval_metrics,
)
from src.index import get_embed_model
from src.llm import LocalLLM, free_gpu
from src.metrics_rubric import (
    RUBRIC_TARGETS,
    attach_relevant_chunk_ids,
    build_rubric_summary_table,
    compute_llm_judge_df,
    compute_ragas_df,
    compute_rouge_df,
    compute_semantic_df,
)
from src.rag import PROMPT_VERSION, REFUSAL, DenguideRAG, build_messages, get_reranker, is_refusal

CHROMA_DOH_SRC = REPO_DIR / "outputs" / "chroma_db"
CHUNKS_PATH = REPO_DIR / "outputs" / "data" / "processed" / "chunks.jsonl"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"
OUT_DIR = REPO_DIR / "runs" / "Run09_Final_rubric-eval"


def run_shared_retrieval(questions, device):
    """Run BGE-M3(10) -> bge-reranker-v2-m3 (K=2, >=0.5917) ONCE so both models share identical contexts."""
    print("\n=== STAGE 1: Shared Retrieval + Reranker (Cat 01) ===", flush=True)
    embed_model = get_embed_model(device=device)
    reranker = get_reranker(device=device)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copy_dir = Path(tmp) / "chroma_db"
        shutil.copytree(CHROMA_DOH_SRC, copy_dir)
        client = chromadb.PersistentClient(path=str(copy_dir))
        col = client.get_collection(CONFIG["collection"])
        index = VectorStoreIndex.from_vector_store(
            ChromaVectorStore(chroma_collection=col), embed_model=embed_model
        )
        rag = DenguideRAG(
            index,
            llm=None,
            top_k=CONFIG["top_k"],
            cutoff=CONFIG["reranker_cutoff"],
            reranker=reranker,
            candidate_k=CONFIG["candidate_k"],
        )

        cached = []
        for q in questions.itertuples():
            t0 = time.perf_counter()
            hits = rag.retrieve(q.question)
            used = rag.relevant(hits)
            ret_s = round(time.perf_counter() - t0, 3)
            gold = _gold(q.gold_pages)
            cached.append({
                "id": q.id,
                "type": q.type,
                "in_scope": int(q.in_scope),
                "question": q.question,
                "reference_answer": q.reference_answer,
                "gold_pages": str(q.gold_pages or ""),
                "retrieval_s": ret_s,
                "top_score": hits[0]["score"] if hits else -1.0,
                "hits": hits,
                "used": used,
                "relevant_flags": [bool(gold & _hit_pages(h)) for h in hits],
            })

    ret_df = pd.DataFrame([
        {
            "id": c["id"],
            "type": c["type"],
            "in_scope": c["in_scope"],
            "gold_pages": c["gold_pages"],
            "top_score": c["top_score"],
            "passed_gate": int(bool(c["used"])),
            "retrieved_chunk_ids": " | ".join(h["chunk_id"] for h in c["hits"]),
            "retrieved_pages": " | ".join(h["pages"] for h in c["hits"]),
            "relevant_flags": c["relevant_flags"],
        }
        for c in cached
    ])
    if CHUNKS_PATH.exists():
        ret_df = attach_relevant_chunk_ids(ret_df, CHUNKS_PATH)
    ret_df.to_csv(OUT_DIR / "retrieval_cat01.csv", index=False)
    print("Cat 01 Retrieval Metrics:", retrieval_metrics(ret_df), flush=True)

    # Free GPU memory completely before loading 8B / 31B LLMs
    del reranker, embed_model, index
    free_gpu()
    return cached, ret_df


def generate_for_model(model_label, model_id, cached_retrieval, out_csv):
    """Generate 50 unseen answers with one LLM using identical pre-retrieved contexts + Cat 06 telemetry."""
    print(f"\n=== STAGE 2: Generating 50 Unseen Answers ({model_label} = {model_id}) ===", flush=True)
    llm = LocalLLM(model_label, model_id=model_id)
    llm.smoke_test()

    rows = []
    for c in cached_retrieval:
        used = c["used"]
        if not used:
            text = REFUSAL
            refused = True
            latency_s = c["retrieval_s"]
            ttft_s = None
            tok_per_s = None
            in_tok = out_tok = tot_tok = 0
        else:
            msgs = build_messages(c["question"], used)
            m = llm.generate_with_metrics(msgs)
            text = m["text"]
            refused = is_refusal(text)
            latency_s = round(c["retrieval_s"] + m["gen_latency_s"], 3)
            ttft_s = round(c["retrieval_s"] + m["ttft_s"], 3)
            tok_per_s = m["gen_tok_per_s"]
            in_tok = m["input_tokens"]
            out_tok = m["output_tokens"]
            tot_tok = m["total_tokens"]

        given = set().union(*[_hit_pages(h) for h in used]) if used else set()
        cited = set() if refused else cited_pages(text)
        rows.append({
            "id": c["id"],
            "model": model_label,
            "model_id": model_id,
            "type": c["type"],
            "in_scope": c["in_scope"],
            "question": c["question"],
            "reference_answer": c["reference_answer"],
            "gold_pages": c["gold_pages"],
            "answer": text,
            "refused": refused,
            "latency_s": latency_s,
            "ttft_s": ttft_s,
            "gen_tok_per_s": tok_per_s,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "top_score": c["top_score"],
            "retrieved_chunk_ids": " | ".join(h["chunk_id"] for h in c["hits"]),
            "retrieved_pages": " | ".join(h["pages"] for h in c["hits"]),
            "used_pages": " | ".join(h["pages"] for h in used),
            "relevant_flags": c["relevant_flags"],
            "context": "\n\n".join(f"[p. {h['pages']}] {h['text']}" for h in used),
            "used_contexts_json": json.dumps([h["text"] for h in used], ensure_ascii=False),
            "pages_given": _sorted_pages(given),
            "pages_cited": _sorted_pages(cited),
            "cited_not_given": _sorted_pages(cited - given),
            "prompt_version": PROMPT_VERSION,
        })
        print(
            f"  {c['id']} | lat={latency_s:>5}s | ttft={str(ttft_s):>5}s | "
            f"tps={str(tok_per_s):>5} | ref={refused} | {text[:55]!r}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    if CHUNKS_PATH.exists():
        df = attach_relevant_chunk_ids(df, CHUNKS_PATH)
    df.to_csv(out_csv, index=False)
    llm.unload()
    gc.collect()
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-model", default=CONFIG["llms"]["Qwen3-8B"])
    parser.add_argument("--gemma-model", default=CONFIG["llms"]["Gemma 4 31B"])
    parser.add_argument("--judge-model", default=CONFIG["judge_model"])
    parser.add_argument("--skip-gen", action="store_true", help="Reuse saved raw CSVs and run scoring only")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip Cat 04 RAGAS")
    parser.add_argument("--skip-judge", action="store_true", help="Skip Cat 05 LLM-as-a-Judge")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Run 09 on device={device} | judge={args.judge_model}", flush=True)

    qwen_raw = OUT_DIR / "unseen_qwen3-8b_raw.csv"
    gemma_raw = OUT_DIR / "unseen_gemma4_raw.csv"
    gemma_label = "Gemma 4 26B-A4B" if "26b" in args.gemma_model.lower() else "Gemma 4 31B"

    if not args.skip_gen:
        questions = load_questions(UNSEEN_CSV)
        cached, _ = run_shared_retrieval(questions, device)
        qwen_df = generate_for_model("Qwen3-8B", args.qwen_model, cached, qwen_raw)
        gemma_df = generate_for_model(gemma_label, args.gemma_model, cached, gemma_raw)
    else:
        import ast
        qwen_df = pd.read_csv(qwen_raw)
        gemma_df = pd.read_csv(gemma_raw)
        for d in (qwen_df, gemma_df):
            if isinstance(d["relevant_flags"].iloc[0], str):
                d["relevant_flags"] = d["relevant_flags"].apply(ast.literal_eval)

    # Stage 3: Categories 02, 03, 04, 05
    print("\n=== STAGE 3: Scoring Categories 02-05 ===", flush=True)
    embed_model = get_embed_model(device=device)
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    scored = {}
    for label, df, fname in [
        ("Qwen3-8B", qwen_df, "unseen_qwen3-8b_scored.csv"),
        (gemma_label, gemma_df, "unseen_gemma4_scored.csv"),
    ]:
        print(f"\n--- Scoring {label} ---", flush=True)
        df = compute_rouge_df(df)
        df = compute_semantic_df(df, embed_model=embed_model, device=device)
        if api_key and not args.skip_ragas:
            print(f"  Running RAGAS (Cat 04) with {args.judge_model} ...", flush=True)
            df = compute_ragas_df(df, api_key=api_key, embed_model=embed_model, judge_model=args.judge_model)
        elif not api_key:
            print("  [WARN] GEMINI_API_KEY not set — skipping Cat 04 RAGAS.", flush=True)
        if api_key and not args.skip_judge:
            print(f"  Running LLM-as-a-Judge (Cat 05) with {args.judge_model} ...", flush=True)
            df = compute_llm_judge_df(df, api_key=api_key, judge_model=args.judge_model)
        elif not api_key:
            print("  [WARN] GEMINI_API_KEY not set — skipping Cat 05 LLM-as-a-Judge.", flush=True)

        df.to_csv(OUT_DIR / fname, index=False)
        scored[label] = df

    summary = build_rubric_summary_table(scored)
    summary.to_csv(OUT_DIR / "rubric_summary.csv", index=False)
    print("\n=== RUN 09 MASTER RUBRIC SUMMARY (vs. TARGETS) ===")
    print(summary.T.to_string())
    print("\nRubric Targets:", json.dumps(RUBRIC_TARGETS, indent=2))
    print(f"\nSaved all Run 09 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
