"""
Run 14 (3-Vendor Independence Comparison):
  Reuses Run13_DOH_all_targets/cached_retrieval.json + Qwen3-8B & Gemma 4 26B-A4B scored CSVs,
  and evaluates Cohere Command-R (08-2024, 32B) and Meta Llama 3.3 70B Instruct in 4-bit NF4
  under identical Prompt v3.4 + Phi-4 + multilingual-e5-base scoring.

Usage:
  PYTHONPATH=. python scripts/run_colab_run14_3vendor.py --models both --stage all
  PYTHONPATH=. python scripts/run_colab_run14_3vendor.py --models commandr --stage all
  PYTHONPATH=. python scripts/run_colab_run14_3vendor.py --models llama33 --stage all
"""
import argparse
import ast
import gc
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TextIteratorStreamer

from src import evaluate as ev
from src.config import CONFIG, REPO_DIR
from src.metrics_rubric import (
    build_rubric_summary_table,
    compute_rouge_df,
    compute_semantic_df,
)
from src.rag import PROMPT_VERSION, REFUSAL, SYSTEM_PROMPT, format_context

RUN13_DIR = REPO_DIR / "runs" / "Run13_DOH_all_targets"
OUT_DIR = REPO_DIR / "runs" / "Run14_3vendor_final"

CANDIDATES = {
    "commandr": ("Command-R 32B", "CohereLabs/c4ai-command-r-08-2024", "unseen_commandr-32b"),
    "llama33": ("Llama 3.3 70B", "meta-llama/Llama-3.3-70B-Instruct", "unseen_llama33-70b"),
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


def load_4bit_model(model_id):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    return tok, model


def generate_stream(tok, model, messages, max_new_tokens=512):
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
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
    chunks = []
    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    for piece in streamer:
        if first_t is None and piece:
            first_t = time.perf_counter()
        chunks.append(piece)
    thread.join()
    t1 = time.perf_counter()

    text = "".join(chunks).strip()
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


def stage_generate(key):
    label, model_id, stem = CANDIDATES[key]
    cached = json.loads((RUN13_DIR / "cached_retrieval.json").read_text(encoding="utf-8"))
    print(f"\n=== STAGE 2 (Run14_3vendor_final): {label} ({model_id}) ===", flush=True)
    tok, model = load_4bit_model(model_id)

    cutoff = CONFIG["reranker_cutoff"]
    rows = []
    for item in cached:
        qid = item["id"]
        q = item["question"]
        top_score = float(item["top_score"])
        used = item["used"]
        hits = item["hits"]
        passed = top_score >= cutoff and len(used) > 0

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
            user_msg = f"Excerpts:\n{ctx}\n\nQuestion: {q}"
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            ans, m = generate_stream(tok, model, messages, max_new_tokens=CONFIG["max_new_tokens"])
            refused = REFUSAL.lower() in ans.lower() or "not covered by the" in ans.lower()

        pages_given = sorted({p.strip() for h in used for p in str(h.get("pages", "")).split(",") if p.strip()})
        pages_cited = sorted(set(ev.cited_pages(ans))) if hasattr(ev, "cited_pages") else []
        cited_not_given = [p for p in pages_cited if p not in pages_given]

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
            "top_score": top_score,
            "k_used": len(used),
            "retrieved_sources": " | ".join(h.get("source_doc", "DOH CPG 2023") for h in hits),
            "retrieved_chunk_ids": " | ".join(str(h.get("chunk_id", "")) for h in hits),
            "retrieved_pages": " | ".join(str(h.get("pages", "")) for h in hits),
            "used_pages": " | ".join(str(h.get("pages", "")) for h in used),
            "relevant_flags": item["relevant_flags"],
            "context": ctx,
            "used_contexts_json": json.dumps([h["text"] for h in used], ensure_ascii=False),
            "pages_given": ";".join(pages_given),
            "pages_cited": ";".join(pages_cited),
            "cited_not_given": ";".join(cited_not_given),
            "prompt_version": PROMPT_VERSION,
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / f"{stem}_raw.csv", index=False)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()


def parse_json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def stage_score(model_keys, device):
    print("\n=== STAGE 3 (Run14_3vendor_final): Scoring Cat 02-05 (ROUGE, BERTScore, E5-base, Phi-4) ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Copy Run13 retrieval + retained baseline models (Qwen3-8B & Gemma 4 26B-A4B)
    for fn in [
        "cached_retrieval.json",
        "retrieval_cat01.csv",
        "unseen_qwen3-8b_scored.csv",
        "unseen_gemma4-26b-a4b_scored.csv",
    ]:
        shutil.copy2(RUN13_DIR / fn, OUT_DIR / fn)

    # Load Phi-4 independent judge once
    phi_tok, phi_model = load_4bit_model("microsoft/Phi-4")

    for key in model_keys:
        label, _, stem = CANDIDATES[key]
        raw_path = OUT_DIR / f"{stem}_raw.csv"
        if not raw_path.exists():
            continue
        df = pd.read_csv(raw_path)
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
            messages = [{"role": "user", "content": prompt}]
            txt = phi_tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = phi_tok(txt, return_tensors="pt").to(phi_model.device)
            with torch.no_grad():
                out = phi_model.generate(
                    **enc,
                    max_new_tokens=220,
                    do_sample=False,
                    pad_token_id=phi_tok.pad_token_id,
                )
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

    # Build combined master summary across Qwen3-8B, Gemma 4 26B-A4B, and new candidate(s)
    scored = {}
    all_entries = [
        ("Qwen3-8B", "unseen_qwen3-8b_scored.csv"),
        ("Gemma 4 26B-A4B", "unseen_gemma4-26b-a4b_scored.csv"),
    ] + [(CANDIDATES[k][0], f"{CANDIDATES[k][2]}_scored.csv") for k in model_keys]

    for label, fn in all_entries:
        fp = OUT_DIR / fn
        if not fp.exists():
            continue
        d = pd.read_csv(fp)
        d["relevant_flags"] = d["relevant_flags"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        scored[label] = d

    summary = build_rubric_summary_table(scored)
    summary.to_csv(OUT_DIR / "rubric_summary_4models.csv", index=False)
    print("\n=== Run14_3vendor_final MASTER SUMMARY ===")
    print(summary.T.to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", choices=["commandr", "llama33", "both"], default="both")
    parser.add_argument("--stage", choices=["all", "commandr", "llama33", "score"], default="all")
    args = parser.parse_args()

    keys = ["commandr", "llama33"] if args.models == "both" else [args.models]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.stage == "all":
        for k in keys:
            subprocess.run([sys.executable, __file__, "--models", args.models, "--stage", k], check=True)
        subprocess.run([sys.executable, __file__, "--models", args.models, "--stage", "score"], check=True)
        return

    if args.stage in CANDIDATES:
        stage_generate(args.stage)
    elif args.stage == "score":
        stage_score(keys, device)


if __name__ == "__main__":
    main()
