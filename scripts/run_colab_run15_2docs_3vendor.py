"""
Run 15 (Final 2-Docs Curated Corpus + 3 Unrelated Open-Weight Vendors):
  Corpus: Philippine DOH CPG 2023 (151 chunks) + Curated India NCVBDC 2023 (36 chunks) = 187 chunks
  Retrieval: BGE-M3(10) -> BAAI/bge-reranker-v2-m3, Adaptive K in [1, 2] (gate=0.35, sec=0.95) + Bilingual Norm
  Models: Qwen3-8B (Alibaba), Gemma 4 26B-A4B (Google MoE), Llama 3.3 70B (Meta, 4-bit NF4)
  Scoring: ROUGE, BERTScore (xlm-roberta-base), Cosine (intfloat/multilingual-e5-base), Phi-4 (RAGAS + Judge)
  Each stage runs in a fresh subprocess and clears generator HF weight caches right after saving.

Usage:
  PYTHONPATH=. python scripts/run_colab_run15_2docs_3vendor.py --stage all
"""
import argparse
import ast
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Thread

import chromadb
import numpy as np
import pandas as pd
import torch
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.vector_stores.chroma import ChromaVectorStore
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

from src import evaluate as ev
from src.config import CONFIG, REPO_DIR, resolve_source_meta
from src.index import get_embed_model
from src.metrics_rubric import (
    attach_relevant_chunk_ids,
    build_rubric_summary_table,
    compute_rouge_df,
    compute_semantic_df,
)
from src.rag import (
    PROMPT_VERSION,
    REFUSAL,
    SYSTEM_PROMPT,
    DenguideRAG,
    build_messages,
    format_context,
    get_reranker,
)

OUT_DIR = REPO_DIR / "runs" / "Run15_2docs_3vendor_final"
CHUNKS_2DOCS = REPO_DIR / "runs" / "Exp_2Docs_DOH_NCVBDC" / "chunks_2docs.jsonl"

MODELS = {
    "gen_qwen":    ("Qwen3-8B",        "Qwen/Qwen3-8B",                     "unseen_qwen3-8b",        "bf16"),
    "gen_gemma26": ("Gemma 4 26B-A4B", "google/gemma-4-26B-A4B-it",         "unseen_gemma4-26b-a4b",  "bf16"),
    "gen_llama33": ("Llama 3.3 70B",   "meta-llama/Llama-3.3-70B-Instruct", "unseen_llama33-70b",     "4bit"),
}

PHI4_JUDGE_PROMPT = """You are an independent clinical RAG evaluator grading a dengue primary-care assistant.
Score the assistant's answer strictly from the retrieved excerpts and reference answer.

Question: {question}
In-scope (1=yes, 0=out-of-scope): {in_scope}
Reference answer: {reference_answer}
Retrieved excerpts:
{context}

Assistant answer:
{answer}

Return ONLY a single JSON object with keys:
{{
  "correctness": 1-5,
  "completeness": 1-5,
  "relevance": 1-5,
  "coherence": 1-5,
  "hallucination_free": 1-5,
  "ragas_faithfulness": 0.0-1.0,
  "ragas_response_relevancy": 0.0-1.0,
  "ragas_context_precision": 0.0-1.0,
  "ragas_context_recall": 0.0-1.0,
  "ragas_factual_correctness": 0.0-1.0,
  "rationale": "one brief sentence"
}}
Rules:
- If in_scope=0 and the assistant properly refused, give 5 on all 1-5 metrics and 1.0 on faithfulness, response_relevancy, and factual_correctness (0.0 on context_precision/context_recall).
- Return valid JSON only, no markdown fences."""


def clear_hf_cache(model_id):
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    slug = "models--" + model_id.replace("/", "--")
    target = hub / slug
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
        print(f"Cleared HF cache: {target}", flush=True)
    xet = hub.parent / "xet"
    if xet.exists():
        shutil.rmtree(xet, ignore_errors=True)


def find_unseen_csv():
    candidates = [
        REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv",
        REPO_DIR / "workspace" / "eval" / "unseen" / "unseen_questions.csv",
        Path(os.environ.get("DENGUIDE_DIR", "")) / "eval" / "unseen" / "unseen_questions.csv",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"unseen_questions.csv not found in: {candidates}")


def stage_retrieval(device):
    print("\n=== STAGE 1 (Run15_2docs_3vendor_final): 2-Docs (187 chunks) + Adaptive K [1,2] + Bilingual Norm ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(l) for l in CHUNKS_2DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_2DOCS}", flush=True)

    embed_model = get_embed_model(device=device)
    reranker = get_reranker(device=device)

    tmp_dir = Path(tempfile.mkdtemp(prefix="chroma_2docs_"))
    try:
        client = chromadb.PersistentClient(path=str(tmp_dir))
        col = client.get_or_create_collection("denguide_2docs")
        vs = ChromaVectorStore(chroma_collection=col)
        sc = StorageContext.from_defaults(vector_store=vs)
        docs = []
        for c in chunks:
            smeta = resolve_source_meta(c.get("source_doc", "DOH CPG 2023"))
            docs.append(Document(
                id_=str(c["chunk_id"]),
                text=c["text"],
                metadata={
                    "chunk_id": str(c["chunk_id"]),
                    "source_id": smeta["source_id"],
                    "source_doc": smeta["source_doc"],
                    "source_role": smeta["source_role"],
                    "jurisdiction": smeta["jurisdiction"],
                    "pages": c["pages"],
                    "question": c.get("question", ""),
                    "section": c.get("section", ""),
                    "chapter": c.get("chapter", ""),
                },
            ))
        index = VectorStoreIndex.from_documents(docs, storage_context=sc, embed_model=embed_model, show_progress=True)
        rag = DenguideRAG(index=index, llm=None, reranker=reranker)

        qs = ev.load_questions(find_unseen_csv())
        qs = attach_relevant_chunk_ids(qs, CHUNKS_2DOCS)

        cached, ret_rows = [], []
        src_counts = {}
        for r in qs.itertuples():
            t0 = time.perf_counter()
            hits = rag.retrieve(r.question)
            used = rag.relevant(hits)
            ret_s = round(time.perf_counter() - t0, 3)

            gold_set = set(str(r.gold_pages).split(";")) if int(r.in_scope) == 1 else set()
            flags = [bool(set(str(h.get("pages", "")).split(",")) & gold_set) for h in used]
            for h in used:
                sd = h.get("source_doc", "DOH CPG 2023")
                src_counts[sd] = src_counts.get(sd, 0) + 1

            top_score = float(hits[0]["score"]) if hits else 0.0
            cached.append({
                "id": r.id,
                "type": r.type,
                "in_scope": int(r.in_scope),
                "question": r.question,
                "reference_answer": r.reference_answer,
                "gold_pages": r.gold_pages,
                "relevant_chunk_ids": r.relevant_chunk_ids,
                "retrieval_s": ret_s,
                "top_score": round(top_score, 4),
                "hits": hits,
                "used": used,
                "relevant_flags": flags,
            })
            ret_rows.append({
                "id": r.id,
                "type": r.type,
                "in_scope": int(r.in_scope),
                "gold_pages": r.gold_pages,
                "top_score": round(top_score, 4),
                "k_used": len(used),
                "passed_gate": len(used) > 0,
                "retrieved_sources": " | ".join(h.get("source_doc", "DOH CPG 2023") for h in used),
                "retrieved_chunk_ids": " | ".join(str(h.get("chunk_id", "")) for h in used),
                "retrieved_pages": " | ".join(str(h.get("pages", "")) for h in used),
                "relevant_flags": flags,
                "relevant_chunk_ids": r.relevant_chunk_ids,
            })

        (OUT_DIR / "cached_retrieval.json").write_text(json.dumps(cached, ensure_ascii=False), encoding="utf-8")
        ret_df = pd.DataFrame(ret_rows)
        ret_df.to_csv(OUT_DIR / "retrieval_cat01.csv", index=False)

        rm = ev.retrieval_metrics(ret_df)
        in_passed = int(ret_df[ret_df["in_scope"] == 1]["passed_gate"].sum())
        oos_ref = int((~ret_df[ret_df["in_scope"] == 0]["passed_gate"]).sum())
        avg_k = round(float(ret_df[ret_df["in_scope"] == 1]["k_used"].mean()), 2)
        tot_s = sum(src_counts.values()) or 1
        src_pct = {k: round(100.0 * v / tot_s, 1) for k, v in src_counts.items()}
        print(f"[2docs] Cat 01: {rm} | avg_K={avg_k} | in_scope={in_passed}/43 | oos_refused={oos_ref}/7 | sources={src_pct}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def load_model(model_id, mode):
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    if mode == "4bit":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", dtype=torch.bfloat16
        )
    model.eval()
    return tok, model


def strip_thinking(text):
    return re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", text, flags=re.S).strip()


def generate_stream(tok, model, messages, max_new_tokens=512):
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt = tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        prompt = tok.apply_chat_template(messages, **kwargs)

    enc = tok(prompt, return_tensors="pt").to(model.device)
    in_tok = int(enc["input_ids"].shape[1])

    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        streamer=streamer,
    )
    t0 = time.perf_counter()
    first_t = None
    pieces = []
    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    for p in streamer:
        if first_t is None and p:
            first_t = time.perf_counter()
        pieces.append(p)
    thread.join()
    t1 = time.perf_counter()

    text = strip_thinking("".join(pieces))
    out_tok = len(tok.encode(text, add_special_tokens=False))
    lat = t1 - t0
    ttft = (first_t - t0) if first_t is not None else lat
    tps = (out_tok / lat) if lat > 0 else 0.0
    return text, {
        "latency_s": round(lat, 3),
        "ttft_s": round(ttft, 3),
        "gen_tok_per_s": round(tps, 2),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
    }


def stage_generate(stage_key):
    label, model_id, stem, mode = MODELS[stage_key]
    cached = json.loads((OUT_DIR / "cached_retrieval.json").read_text(encoding="utf-8"))
    print(f"\n=== STAGE 2 (Run15_2docs_3vendor_final): {label} ({model_id}, {mode}) ===", flush=True)
    tok, model = load_model(model_id, mode)

    rows = []
    for item in cached:
        qid = item["id"]
        q = item["question"]
        used = item["used"]
        hits = item["hits"]
        passed = len(used) > 0

        if not passed:
            ans = REFUSAL
            refused = True
            ctx = ""
            m = {
                "latency_s": round(float(item["retrieval_s"]), 3),
                "ttft_s": None,
                "gen_tok_per_s": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }
        else:
            ctx = format_context(used)
            messages = build_messages(q, used)
            ans, m = generate_stream(tok, model, messages, max_new_tokens=CONFIG["max_new_tokens"])
            refused = REFUSAL.lower() in ans.lower() or "not covered by the" in ans.lower()

        pages_given = sorted({p.strip() for h in used for p in str(h.get("pages", "")).split(",") if p.strip()})
        pages_cited = sorted(set(ev.cited_pages(ans))) if hasattr(ev, "cited_pages") else []
        cited_not_given = [p for p in pages_cited if p not in pages_given]
        src_val = ev.validate_source_citations(ans, used, refused=refused)

        print(
            f"  {qid} (K={len(used)}) | lat={m['latency_s']}s | ttft={m['ttft_s']}s | "
            f"tps={m['gen_tok_per_s']} | ref={refused} | '{ans[:48]}'",
            flush=True,
        )
        rows.append({
            "id": qid,
            "model": label,
            "model_id": model_id,
            "type": item["type"],
            "in_scope": item["in_scope"],
            "question": q,
            "reference_answer": item["reference_answer"],
            "gold_pages": item["gold_pages"],
            "answer": ans,
            "refused": refused,
            "latency_s": m["latency_s"],
            "ttft_s": m["ttft_s"],
            "gen_tok_per_s": m["gen_tok_per_s"],
            "input_tokens": m["input_tokens"],
            "output_tokens": m["output_tokens"],
            "total_tokens": m["total_tokens"],
            "top_score": item["top_score"],
            "k_used": len(used),
            "retrieved_sources": " | ".join(h.get("source_doc", "DOH CPG 2023") for h in used),
            "retrieved_chunk_ids": " | ".join(str(h.get("chunk_id", "")) for h in used),
            "retrieved_pages": " | ".join(str(h.get("pages", "")) for h in used),
            "used_pages": " | ".join(str(h.get("pages", "")) for h in used),
            "relevant_flags": item["relevant_flags"],
            "context": ctx,
            "used_contexts_json": json.dumps([h["text"] for h in used], ensure_ascii=False),
            "pages_given": ";".join(pages_given),
            "pages_cited": ";".join(pages_cited),
            "cited_not_given": ";".join(cited_not_given),
            "prompt_version": PROMPT_VERSION,
            "relevant_chunk_ids": item["relevant_chunk_ids"],
            "source_citation_valid": src_val["source_citation_valid"],
            "wrong_source_citations": ";".join(src_val["wrong_source_citations"]),
            "unsupported_page_citations": ";".join(src_val["unsupported_page_citations"]),
            "missing_citation": src_val["missing_citation"],
        })

    pd.DataFrame(rows).to_csv(OUT_DIR / f"{stem}_raw.csv", index=False)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    clear_hf_cache(model_id)


def parse_json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def stage_score(device):
    print("\n=== STAGE 3 (Run15_2docs_3vendor_final): Scoring Cat 02-05 (ROUGE, BERTScore, E5-base, Phi-4) ===", flush=True)
    phi_tok, phi_model = load_model("microsoft/Phi-4", "4bit")

    scored = {}
    for stage_key, (label, _, stem, _) in MODELS.items():
        df = pd.read_csv(OUT_DIR / f"{stem}_raw.csv")
        df = compute_rouge_df(df)
        df = compute_semantic_df(df, embed_model=None, sim_model="intfloat/multilingual-e5-base", device=device)

        print(f"\n--- Judging {label} ({len(df)} queries) with Phi-4 ---", flush=True)
        j_rows = []
        t0 = time.perf_counter()
        for idx, r in enumerate(df.itertuples(), 1):
            prompt = PHI4_JUDGE_PROMPT.format(
                question=r.question,
                in_scope=r.in_scope,
                reference_answer=r.reference_answer,
                context=str(r.context or "")[:3000] or "(none - gated refusal)",
                answer=r.answer,
            )
            txt = phi_tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            enc = phi_tok(txt, return_tensors="pt").to(phi_model.device)
            with torch.no_grad():
                out = phi_model.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=phi_tok.pad_token_id)
            gen = phi_tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            obj = parse_json_obj(gen)
            j_rows.append({
                "judge_correctness": obj.get("correctness", np.nan),
                "judge_completeness": obj.get("completeness", np.nan),
                "judge_relevance": obj.get("relevance", np.nan),
                "judge_coherence": obj.get("coherence", np.nan),
                "judge_hallucination_free": obj.get("hallucination_free", np.nan),
                "judge_rationale": obj.get("rationale", ""),
                "ragas_faithfulness": obj.get("ragas_faithfulness", np.nan),
                "ragas_response_relevancy": obj.get("ragas_response_relevancy", np.nan),
                "ragas_context_precision": obj.get("ragas_context_precision", np.nan),
                "ragas_context_recall": obj.get("ragas_context_recall", np.nan),
                "ragas_factual_correctness": obj.get("ragas_factual_correctness", np.nan),
            })
            if idx % 10 == 0:
                print(f"  [{label}] {idx}/{len(df)} judged ({time.perf_counter() - t0:.1f}s)", flush=True)

        j_df = pd.DataFrame(j_rows)
        for col in j_df.columns:
            df[col] = j_df[col].values
        df.to_csv(OUT_DIR / f"{stem}_scored.csv", index=False)

        d_eval = df.copy()
        d_eval["relevant_flags"] = d_eval["relevant_flags"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        scored[label] = d_eval

    summary = build_rubric_summary_table(scored)
    summary.to_csv(OUT_DIR / "rubric_summary_3models.csv", index=False)
    print("\n=== Run15_2docs_3vendor_final 3-MODEL MASTER SUMMARY ===")
    print(summary.T.to_string())


def main():
    global OUT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "retrieval", "gen_qwen", "gen_gemma26", "gen_llama33", "score"], default="all")
    parser.add_argument("--out-name", default="Run15_2docs_3vendor_final", help="Folder under runs/")
    args = parser.parse_args()
    OUT_DIR = REPO_DIR / "runs" / args.out_name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.stage == "all":
        for st in ["retrieval", "gen_qwen", "gen_gemma26", "gen_llama33", "score"]:
            subprocess.run([sys.executable, __file__, "--stage", st, "--out-name", args.out_name], check=True)
        return
    if args.stage == "retrieval":
        stage_retrieval(device)
    elif args.stage in MODELS:
        stage_generate(args.stage)
    elif args.stage == "score":
        stage_score(device)


if __name__ == "__main__":
    main()
