"""
Colab A100-80GB / G4 GPU Runner for Run 11 (All 4 Tweaks):
  - Dev-validated reranker cutoff 0.35 + Adaptive K in [1, 3] (secondary floor 0.35)
  - Bilingual Tagalog->English retrieval query normalization
  - Prompt v3.2 (concise 1-3 sentences, <= 80 words)
  - Supports --corpus doh (151 chunks) and --corpus 2docs (187 chunks)
  - Supports --stage all | retrieval | gen_qwen | gen_gemma31 | gen_gemma26 | score
    When --stage all is used, each stage runs in a fresh subprocess (0 MiB leftover VRAM!).
"""
import argparse, ast, json, re, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

import chromadb
import numpy as np
import pandas as pd
import torch
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import CONFIG, REPO_DIR
from src.evaluate import _gold, _hit_pages, _sorted_pages, cited_pages, load_questions, retrieval_metrics
from src.index import chunks_to_nodes, get_embed_model
from src.ingest import load_jsonl
from src.llm import LocalLLM, free_gpu
from src.metrics_rubric import (
    attach_relevant_chunk_ids,
    build_rubric_summary_table,
    compute_rouge_df,
    compute_semantic_df,
    strip_citations,
)
from src.rag import PROMPT_VERSION, REFUSAL, DenguideRAG, build_messages, get_reranker, is_refusal

DOH_CHUNKS = REPO_DIR / "outputs" / "data" / "processed" / "chunks.jsonl"
CHUNKS_2DOCS = REPO_DIR / "runs" / "Exp_2Docs_DOH_NCVBDC" / "chunks_2docs.jsonl"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"
JUDGE_ID = "microsoft/Phi-4"

MODELS = {
    "gen_qwen": ("Qwen3-8B", "Qwen/Qwen3-8B", "unseen_qwen3-8b"),
    "gen_gemma31": ("Gemma 4 31B", "google/gemma-4-31B-it", "unseen_gemma4-31b"),
    "gen_gemma26": ("Gemma 4 26B-A4B", "google/gemma-4-26B-A4B-it", "unseen_gemma4-26b-a4b"),
}

JUDGE_PROMPT = """Score this dengue primary-care RAG chatbot answer from 1 (very poor) to 5 (excellent):
- correctness: factual accuracy vs. reference answer (for out-of-scope, a clean refusal = 5).
- completeness: covers key recommendation, qualifiers, and certainty/strength in the reference answer.
- relevance: directly answers the user question without off-topic filler.
- coherence: clear, concise, and matches question language (English for English Qs; Taglish for Taglish Qs).
- hallucination_free: zero unsupported claims or fabricated citations (5 = completely grounded).

Return ONLY JSON: {{"correctness": int, "completeness": int, "relevance": int, "coherence": int, "hallucination_free": int, "rationale": "1 short sentence"}}

Question: {question}
In-scope: {in_scope}
Reference answer: {reference_answer}
Retrieved context:
{context}
Candidate answer:
{answer}"""

RAGAS_PROMPT = """Score these 5 RAGAS metrics from 0.00 to 1.00 (2 decimal places):
- faithfulness: fraction of claims in Candidate answer supported by Retrieved context.
- response_relevancy: how directly Candidate answer addresses Question.
- context_precision: fraction of Retrieved context relevant to answering Question.
- context_recall: fraction of Reference answer supported by Retrieved context.
- factual_correctness: factual overlap/agreement between Candidate answer and Reference answer.

Return ONLY JSON: {{"faithfulness": float, "response_relevancy": float, "context_precision": float, "context_recall": float, "factual_correctness": float}}

Question: {question}
Reference answer: {reference_answer}
Retrieved context:
{context}
Candidate answer:
{answer}"""


def out_dir_for(corpus):
    return REPO_DIR / "runs" / ("Run11_DOH_tweaked" if corpus == "doh" else "Run11_2docs_tweaked")


def stage_retrieval(corpus, out_dir, device):
    print(f"\n=== [{corpus}] STAGE 1: Adaptive-K [1,3] + Bilingual Norm + Reranker (cutoff=0.35) ===", flush=True)
    chunks = load_jsonl(DOH_CHUNKS if corpus == "doh" else CHUNKS_2DOCS)
    for c in chunks:
        c.setdefault("source_doc", "DOH CPG 2023")
    embed_model = get_embed_model(device=device)
    reranker = get_reranker(device=device)
    questions = load_questions(UNSEEN_CSV)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        client = chromadb.PersistentClient(path=tmp)
        col = client.create_collection(f"run11_{corpus}", configuration={"hnsw": {"space": "cosine"}})
        storage = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=col))
        index = VectorStoreIndex(chunks_to_nodes(chunks), storage_context=storage, embed_model=embed_model, show_progress=True)

        rag = DenguideRAG(
            index, llm=None,
            top_k=CONFIG["top_k"], cutoff=CONFIG["reranker_cutoff"],
            reranker=reranker, candidate_k=CONFIG["candidate_k"],
            adaptive_k=CONFIG["adaptive_k"],
            secondary_cutoff=CONFIG["secondary_reranker_cutoff"],
        )
        cached, src_cnt, k_lens = [], Counter(), []
        for q in questions.itertuples():
            t0 = time.perf_counter()
            hits = rag.retrieve(q.question)
            used = rag.relevant(hits)
            ret_s = round(time.perf_counter() - t0, 3)
            gold = _gold(q.gold_pages)
            k_lens.append(len(hits))
            for h in hits:
                src_cnt[h.get("source_doc", "DOH CPG 2023")] += 1
            cached.append({
                "id": q.id, "type": q.type, "in_scope": int(q.in_scope),
                "question": q.question, "reference_answer": q.reference_answer,
                "gold_pages": str(q.gold_pages or ""), "retrieval_s": ret_s,
                "top_score": hits[0]["score"] if hits else -1.0,
                "hits": hits, "used": used,
                "relevant_flags": [
                    (h.get("source_doc", "DOH CPG 2023") == "DOH CPG 2023") and bool(gold & _hit_pages(h))
                    for h in hits
                ],
            })

    (out_dir / "cached_retrieval.json").write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
    ret_df = pd.DataFrame([
        {
            "id": c["id"], "type": c["type"], "in_scope": c["in_scope"],
            "gold_pages": c["gold_pages"], "top_score": c["top_score"],
            "k_used": len(c["hits"]), "passed_gate": int(bool(c["used"])),
            "retrieved_sources": " | ".join(h.get("source_doc", "DOH CPG 2023") for h in c["hits"]),
            "retrieved_chunk_ids": " | ".join(h["chunk_id"] for h in c["hits"]),
            "retrieved_pages": " | ".join(h["pages"] for h in c["hits"]),
            "relevant_flags": c["relevant_flags"],
        }
        for c in cached
    ])
    if DOH_CHUNKS.exists():
        ret_df = attach_relevant_chunk_ids(ret_df, DOH_CHUNKS)
    ret_df.to_csv(out_dir / "retrieval_cat01.csv", index=False)
    in_ok = int(((ret_df["in_scope"] == 1) & (ret_df["passed_gate"] == 1)).sum())
    oos_ok = int(((ret_df["in_scope"] == 0) & (ret_df["passed_gate"] == 0)).sum())
    tot = sum(src_cnt.values()) or 1
    print(
        f"[{corpus}] Cat 01: {retrieval_metrics(ret_df)} | avg_K={round(np.mean(k_lens), 2)} | "
        f"in_scope={in_ok}/43 | oos_refused={oos_ok}/7 | sources={ {k: round(100*v/tot, 1) for k, v in src_cnt.items()} }",
        flush=True,
    )


def stage_generate(stage_key, out_dir):
    label, model_id, stem = MODELS[stage_key]
    cached = json.loads((out_dir / "cached_retrieval.json").read_text(encoding="utf-8"))
    print(f"\n=== STAGE 2 ({out_dir.name}): {label} ({model_id}) ===", flush=True)
    llm = LocalLLM(label, model_id=model_id)
    llm.smoke_test()

    rows = []
    for c in cached:
        used = c["used"]
        if not used:
            text, refused = REFUSAL, True
            lat_s, ttft_s, tps = c["retrieval_s"], None, None
            in_t = out_t = tot_t = 0
        else:
            m = llm.generate_with_metrics(build_messages(c["question"], used))
            text, refused = m["text"], is_refusal(m["text"])
            lat_s = round(c["retrieval_s"] + m["gen_latency_s"], 3)
            ttft_s = round(c["retrieval_s"] + m["ttft_s"], 3)
            tps = m["gen_tok_per_s"]
            in_t, out_t, tot_t = m["input_tokens"], m["output_tokens"], m["total_tokens"]

        given = set().union(*[_hit_pages(h) for h in used]) if used else set()
        cited = set() if refused else cited_pages(text)
        rows.append({
            "id": c["id"], "model": label, "model_id": model_id,
            "type": c["type"], "in_scope": c["in_scope"],
            "question": c["question"], "reference_answer": c["reference_answer"],
            "gold_pages": c["gold_pages"], "answer": text, "refused": refused,
            "latency_s": lat_s, "ttft_s": ttft_s, "gen_tok_per_s": tps,
            "input_tokens": in_t, "output_tokens": out_t, "total_tokens": tot_t,
            "top_score": c["top_score"], "k_used": len(c["hits"]),
            "retrieved_sources": " | ".join(h.get("source_doc", "DOH CPG 2023") for h in c["hits"]),
            "retrieved_chunk_ids": " | ".join(h["chunk_id"] for h in c["hits"]),
            "retrieved_pages": " | ".join(h["pages"] for h in c["hits"]),
            "used_pages": " | ".join(h["pages"] for h in used),
            "relevant_flags": c["relevant_flags"],
            "context": "\n\n".join(f"[{h.get('source_doc', 'DOH CPG 2023')}, p. {h['pages']}] {h['text']}" for h in used),
            "used_contexts_json": json.dumps([h["text"] for h in used], ensure_ascii=False),
            "pages_given": _sorted_pages(given), "pages_cited": _sorted_pages(cited),
            "cited_not_given": _sorted_pages(cited - given),
            "prompt_version": PROMPT_VERSION,
        })
        print(f"  {c['id']} (K={len(c['hits'])}) | lat={lat_s:>5}s | ttft={str(ttft_s):>5}s | tps={str(tps):>5} | ref={refused} | {text[:48]!r}", flush=True)

    df = pd.DataFrame(rows)
    if DOH_CHUNKS.exists():
        df = attach_relevant_chunk_ids(df, DOH_CHUNKS)
    df.to_csv(out_dir / f"{stem}_raw.csv", index=False)
    llm.unload()
    free_gpu()


def stage_score(out_dir, device):
    print(f"\n=== STAGE 3 ({out_dir.name}): Scoring Cat 02-05 (ROUGE, BERTScore, Cosine, Phi-4) ===", flush=True)
    raw_dfs = {}
    embed_model = get_embed_model(device=device)
    for label, _, stem in MODELS.values():
        d = pd.read_csv(out_dir / f"{stem}_raw.csv")
        if isinstance(d["relevant_flags"].iloc[0], str):
            d["relevant_flags"] = d["relevant_flags"].apply(ast.literal_eval)
        d = compute_rouge_df(d)
        d = compute_semantic_df(d, embed_model=embed_model, device=device)
        raw_dfs[label] = d
    del embed_model
    free_gpu()

    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(JUDGE_ID)
    jmodel = AutoModelForCausalLM.from_pretrained(JUDGE_ID, quantization_config=quant, dtype=torch.bfloat16, device_map="auto")
    jmodel.eval()

    def ask_phi4_json(prompt, max_new_tokens=220):
        msgs = [
            {"role": "system", "content": "You are a strict, objective clinical NLP evaluator. Reply ONLY with a single valid JSON object."},
            {"role": "user", "content": prompt},
        ]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(text, return_tensors="pt", add_special_tokens=False).to(jmodel.device)
        with torch.inference_mode():
            out = jmodel.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tok.pad_token_id or tok.eos_token_id)
        reply = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
        m = re.search(r"\{.*\}", reply, re.DOTALL)
        return json.loads(m.group(0)) if m else {}

    scored = {}
    for label, _, stem in MODELS.values():
        df = raw_dfs[label].copy()
        t0 = time.perf_counter()
        print(f"\n--- Judging {label} (50 queries) ---", flush=True)
        for idx, r in df.iterrows():
            ctx = str(r["context"] or "")[:2400]
            ans = strip_citations(r["answer"])
            try:
                j = ask_phi4_json(JUDGE_PROMPT.format(
                    question=r["question"], in_scope=r["in_scope"],
                    reference_answer=r["reference_answer"],
                    context=ctx or "(none - gated refusal)", answer=r["answer"],
                ))
                for k in ["correctness", "completeness", "relevance", "coherence", "hallucination_free"]:
                    df.at[idx, f"judge_{k}"] = float(j[k]) if k in j else np.nan
                df.at[idx, "judge_rationale"] = str(j.get("rationale", ""))
            except Exception as e:
                df.at[idx, "judge_rationale"] = f"ERR: {e}"
            if ctx.strip():
                try:
                    rg = ask_phi4_json(RAGAS_PROMPT.format(
                        question=r["question"], reference_answer=r["reference_answer"],
                        context=ctx, answer=ans,
                    ), max_new_tokens=160)
                    for k in ["faithfulness", "response_relevancy", "context_precision", "context_recall", "factual_correctness"]:
                        df.at[idx, f"ragas_{k}"] = round(float(rg[k]), 4) if k in rg else np.nan
                except Exception:
                    pass
            if (idx + 1) % 10 == 0:
                print(f"  [{label}] {idx+1}/50 judged ({time.perf_counter()-t0:.1f}s)", flush=True)
        df.to_csv(out_dir / f"{stem}_scored.csv", index=False)
        scored[label] = df

    summary = build_rubric_summary_table(scored)
    summary.to_csv(out_dir / "rubric_summary_3models.csv", index=False)
    print(f"\n=== {out_dir.name} 3-MODEL MASTER SUMMARY ===")
    print(summary.T.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["doh", "2docs"], required=True)
    parser.add_argument("--stage", choices=["all", "retrieval", "gen_qwen", "gen_gemma31", "gen_gemma26", "score"], default="all")
    parser.add_argument("--out-name", default=None, help="Optional folder name under runs/ (e.g. Run12_DOH_final)")
    args = parser.parse_args()

    out_dir = (REPO_DIR / "runs" / args.out_name) if args.out_name else out_dir_for(args.corpus)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.stage == "all":
        for st in ["retrieval", "gen_qwen", "gen_gemma31", "gen_gemma26", "score"]:
            cmd = [sys.executable, __file__, "--corpus", args.corpus, "--stage", st]
            if args.out_name:
                cmd += ["--out-name", args.out_name]
            subprocess.run(cmd, check=True)
        return
    if args.stage == "retrieval":
        stage_retrieval(args.corpus, out_dir, device)
    elif args.stage in MODELS:
        stage_generate(args.stage, out_dir)
    elif args.stage == "score":
        stage_score(out_dir, device)


if __name__ == "__main__":
    main()
