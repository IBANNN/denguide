"""
Run 17 (Generalization fix + fresh held-out stress set)
=======================================================

Why: the Run 12-16 settings were tuned after the 50 "unseen" questions had been seen
(the bilingual glossary even contains phrases copied from U38 and U50, with answer
keywords). The 19/19 rubric score therefore measures fit to that set, not generalization.

What Run 17 does (no edits to src/; everything is applied per config at run time):
  * Two configs evaluated side by side on the same index, reranker and LLMs:
      run16  = frozen Run 16 settings (glossary as-is, Prompt v3.5, K in [1,2], sec 0.95, gate 0.35)
      run17  = settings chosen on the DEV set only by a fixed rule (below), Prompt v4
  * Three question sets:
      dev         eval/dev/dev_questions.csv           (40)  used ONLY to choose run17 settings
      unseen_old  eval/unseen/unseen_50_from_run16.csv (50)  contaminated by Runs 12-16 tuning
      stress      eval/stress/stress_questions_v1.csv  (56)  new held-out set, never used for tuning
  * Run 17 selection rule (fixed before looking at any stress result):
      glossary  in {none, run16 minus the 4 entries copied from unseen questions}
      top_k     in {1..5};  secondary cutoff in {0 (off), 0.1, 0.3, 0.5, 0.7, 0.95}
      gate      tuned on dev with src.evaluate.tune_cutoff
      pick: highest dev hit rate with dev precision@K >= 0.60; ties -> higher MRR ->
            smaller avg K -> glossary "none"
  * Refusal detection fixed: an answer that starts with the supporting-source disclaimer
    ("Not covered by the Philippine DOH ...; supporting guidance from India NCVBDC ...")
    is an answer, not a refusal (Runs 15-16 counted it as a refusal).
  * Stress-set relevance is source-aware (gold_source column), because DOH and India
    page numbers overlap.

Usage (Colab GPU):
  PYTHONPATH=. python scripts/run_colab_run17_generalization.py --stage all
  PYTHONPATH=. python scripts/run_colab_run17_generalization.py --stage retrieval
  PYTHONPATH=. python scripts/run_colab_run17_generalization.py --stage gen_qwen
  PYTHONPATH=. python scripts/run_colab_run17_generalization.py --stage score
Options: --models qwen,gemma26,llama33   --plan run17:stress,run17:unseen_old,run16:stress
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

import numpy as np
import pandas as pd

from src import evaluate as ev
from src import rag as rag_mod
from src.config import CONFIG, REPO_DIR, resolve_source_meta

RUN_NAME = "Run17_generalization"
OUT_DIR = REPO_DIR / "runs" / RUN_NAME
CHUNKS_2DOCS = REPO_DIR / "runs" / "Exp_2Docs_DOH_NCVBDC" / "chunks_2docs.jsonl"

SETS = {
    "dev": REPO_DIR / "eval" / "dev" / "dev_questions.csv",
    "unseen_old": REPO_DIR / "eval" / "unseen" / "unseen_50_from_run16.csv",
    "stress": REPO_DIR / "eval" / "stress" / "stress_questions_v1.csv",
}

MODELS = {
    "qwen":    ("Qwen3-8B",        "Qwen/Qwen3-8B",                     "qwen3-8b",       "bf16"),
    "gemma26": ("Gemma 4 26B-A4B", "google/gemma-4-26B-A4B-it",         "gemma4-26b-a4b", "bf16"),
    "llama33": ("Llama 3.3 70B",   "meta-llama/Llama-3.3-70B-Instruct", "llama33-70b",    "4bit"),
}
DEFAULT_PLAN = ["run17:stress", "run17:unseen_old", "run16:stress"]

# ------------------------------------------------------------------ glossaries
GLOSSARY_RUN16 = dict(rag_mod.FILIPINO_CLINICAL_GLOSSARY)
# Entries copied from unseen questions U38 / U50 (two of them carry answer keywords).
LEAKED_KEYS = ["pitong araw", "lampas limang araw", "sapat na ba", "hindi magka-dengue"]
GLOSSARIES = {
    "run16": GLOSSARY_RUN16,
    "run16_minus_leaked": {k: v for k, v in GLOSSARY_RUN16.items() if k not in LEAKED_KEYS},
    "none": {},
}

# ------------------------------------------------------------------ prompts
PROMPT_V35 = rag_mod.SYSTEM_PROMPT
REFUSAL = rag_mod.REFUSAL
PROMPT_V4 = f"""You are Denguide, an assistant for Filipino primary care providers.
You answer questions using only the guideline excerpts given in the user message. Excerpts come from the Philippine DOH Clinical Practice Guideline on Dengue (2023), the primary source, and sometimes from the India NCVBDC National Guidelines for Clinical Management of Dengue Fever (2023), a supporting reference.

Rules:
1. Use only facts stated in the excerpts. Do not add outside medical knowledge or your own explanations.
2. Cite every sentence with the excerpt it came from, matching its "[Excerpt N | <SOURCE> p. X]" header: (CPG p. X) for DOH CPG excerpts and (India NCVBDC 2023, p. X) for India NCVBDC excerpts. Never cite an India NCVBDC excerpt as (CPG p. X), and never cite study counts or table numbers as pages.
3. Write about the guideline in the third person, for example "The CPG recommends". Never write "we recommend" or "we suggest".
4. Keep the guideline's own verb (recommends, suggests, recommends against, suggests against). When the excerpts state the strength of recommendation and certainty of evidence, include both.
5. Excerpts from the section RECOMMENDATIONS FROM OTHER GROUPS are not DOH recommendations. Name the group, for example "WHO (2009) suggests".
6. If the excerpts answer the question, even partly or in different words from the question, answer with what they say and briefly note anything they do not cover. Reply ONLY with "{REFUSAL}" when none of the excerpts address the topic of the question. Never substitute a different drug, herb, test or intervention for the one asked about.
7. Do not give patient-specific doses or diagnoses that the excerpts do not state.
8. Match the language of the question. English questions get English answers. Reply in natural Filipino or Taglish only if the question contains Filipino or Tagalog words, keeping clinical terms and citations in English.
9. Be concise: 1 to 4 sentences, at most 100 words. Use a short list only when the excerpts give a list. For yes/no questions start with "Yes." or "No." (or "Oo." / "Hindi.")."""

PROMPTS = {"v3.5": PROMPT_V35, "v4": PROMPT_V4}

RUN16_CFG = {"name": "run16", "glossary": "run16", "top_k": 2, "secondary": 0.95,
             "gate": 0.35, "prompt": "v3.5"}

K_GRID = [1, 2, 3, 4, 5]
SEC_GRID = [0.0, 0.1, 0.3, 0.5, 0.7, 0.95]
GATE_GRID = np.round(np.arange(0.01, 0.91, 0.01), 2)
PRECISION_FLOOR = 0.60


# ------------------------------------------------------------------ helpers
def load_set(name):
    df = ev.load_questions(SETS[name])
    if "gold_source" not in df.columns:
        df["gold_source"] = ""
    df["gold_source"] = df["gold_source"].fillna("")
    return df


def normalize(question, glossary):
    low = question.lower()
    glosses = [eng for fil, eng in glossary.items() if re.search(rf"\b{re.escape(fil)}\b", low)]
    if not glosses:
        return question
    return f"{question} ({'; '.join(dict.fromkeys(glosses))})"


def is_relevant(hit, gold_pages, gold_source):
    pages = {p.strip().lower() for p in str(hit.get("pages", "")).split(",") if p.strip()}
    if not (pages & gold_pages):
        return False
    return (not gold_source) or hit.get("source_id") == gold_source


def apply_policy(cands, top_k, secondary, gate):
    """cands sorted best-first. Returns the hits passed to the LLM ([] = gated refusal)."""
    if not cands or cands[0]["score"] < gate:
        return []
    top = cands[:top_k]
    return [top[0]] + [h for h in top[1:] if h["score"] >= secondary]


def is_refusal(answer):
    a = str(answer).strip().lower()
    if "supporting guidance" in a:
        return False
    return a.startswith(REFUSAL.lower().rstrip(".")) or a == REFUSAL.lower()


def build_messages(question, hits, prompt_key):
    old = rag_mod.SYSTEM_PROMPT
    rag_mod.SYSTEM_PROMPT = PROMPTS[prompt_key]
    try:
        return rag_mod.build_messages(question, hits)
    finally:
        rag_mod.SYSTEM_PROMPT = old


def policy_metrics(cand_map, qs, top_k, secondary, gate):
    """Retrieval metrics on in-scope questions + gate behaviour on all."""
    prec, hit, mrr, ks, kept_in, ref_oos = [], [], [], [], [], []
    for r in qs.itertuples():
        used = apply_policy(cand_map[r.id], top_k, secondary, gate)
        if int(r.in_scope) == 0:
            ref_oos.append(len(used) == 0)
            continue
        gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip()}
        flags = [is_relevant(h, gp, r.gold_source) for h in used]
        kept_in.append(len(used) > 0)
        ks.append(len(used))
        prec.append(sum(flags) / len(flags) if flags else 0.0)
        hit.append(1.0 if any(flags) else 0.0)
        mrr.append(next((1 / (i + 1) for i, f in enumerate(flags) if f), 0.0))
    return {
        "precision": round(float(np.mean(prec)), 3), "hit_rate": round(float(np.mean(hit)), 3),
        "mrr": round(float(np.mean(mrr)), 3), "avg_k": round(float(np.mean(ks)), 2),
        "in_scope_kept": round(float(np.mean(kept_in)), 3),
        "oos_refused": round(float(np.mean(ref_oos)), 3) if ref_oos else np.nan,
    }


# ------------------------------------------------------------------ stage 1: retrieval
def stage_retrieval(device):
    import chromadb
    from llama_index.core import Document, StorageContext, VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore
    from src.index import get_embed_model, score_to_cosine

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 1 ({RUN_NAME}): retrieval for all sets x glossaries ===", flush=True)
    chunks = [json.loads(l) for l in CHUNKS_2DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    embed_model = get_embed_model(device=device)
    reranker = rag_mod.get_reranker(device=device)
    sets = {name: load_set(name) for name in SETS}

    tmp_dir = Path(tempfile.mkdtemp(prefix="chroma_run17_"))
    try:
        client = chromadb.PersistentClient(path=str(tmp_dir))
        col = client.get_or_create_collection("denguide_2docs", configuration={"hnsw": {"space": "cosine"}})
        sc = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=col))
        docs = []
        for c in chunks:
            sm = resolve_source_meta(c.get("source_doc", "DOH CPG 2023"))
            docs.append(Document(id_=str(c["chunk_id"]), text=c["text"], metadata={
                "source_id": sm["source_id"], "source_doc": sm["source_doc"],
                "source_role": sm["source_role"], "jurisdiction": sm["jurisdiction"],
                "pages": c["pages"], "section": c.get("section", ""), "chapter": c.get("chapter", ""),
            }))
        index = VectorStoreIndex.from_documents(docs, storage_context=sc, embed_model=embed_model,
                                                show_progress=True)
        retriever = index.as_retriever(similarity_top_k=CONFIG.get("candidate_k", 10))

        # candidates[glossary][set][qid] = reranked list (best first)
        candidates = {g: {s: {} for s in sets} for g in GLOSSARIES}
        for g, gloss in GLOSSARIES.items():
            for sname, qs in sets.items():
                for r in qs.itertuples():
                    t0 = time.perf_counter()
                    q = normalize(r.question, gloss)
                    hits = []
                    for n in retriever.retrieve(q):
                        m = n.node.metadata
                        hits.append({
                            "chunk_id": n.node.node_id, "source_id": m.get("source_id"),
                            "source_doc": m.get("source_doc"), "source_role": m.get("source_role"),
                            "jurisdiction": m.get("jurisdiction"), "pages": str(m.get("pages", "")),
                            "section": m.get("section", ""), "text": n.node.get_content(),
                            "dense_score": round(score_to_cosine(n.score), 4),
                        })
                    scores = reranker.predict([(q, h["text"]) for h in hits]) if hits else []
                    for h, s in zip(hits, scores):
                        h["score"] = round(float(s), 4)
                    hits.sort(key=lambda h: h["score"], reverse=True)
                    for h in hits:
                        h["retrieval_s"] = round(time.perf_counter() - t0, 3)
                    candidates[g][sname][r.id] = hits
                print(f"  retrieved glossary={g:20s} set={sname:10s} n={len(qs)}", flush=True)
        (OUT_DIR / "candidates.json").write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    select_and_cache(candidates, sets)


def select_and_cache(candidates, sets):
    # ---- choose run17 settings on DEV only
    dev = sets["dev"]
    sweep = []
    for g in ["none", "run16_minus_leaked"]:
        cmap = candidates[g]["dev"]
        table = pd.DataFrame([{"in_scope": int(r.in_scope),
                               "top_score": cmap[r.id][0]["score"] if cmap[r.id] else -1.0}
                              for r in dev.itertuples()])
        gate, _ = ev.tune_cutoff(table, grid=GATE_GRID)
        for k in K_GRID:
            for sec in SEC_GRID:
                if k == 1 and sec != SEC_GRID[0]:
                    continue
                m = policy_metrics(cmap, dev, k, sec, gate)
                sweep.append({"glossary": g, "top_k": k, "secondary": sec, "gate": gate, **m})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT_DIR / "dev_selection_sweep.csv", index=False)

    ok = sweep[sweep["precision"] >= PRECISION_FLOOR].copy()
    if ok.empty:
        print("WARNING: no setting reaches the precision floor on dev; using best F1-like score.")
        ok = sweep.copy()
    ok["gloss_rank"] = (ok["glossary"] != "none").astype(int)
    best = ok.sort_values(["hit_rate", "mrr", "avg_k", "gloss_rank"],
                          ascending=[False, False, True, True]).iloc[0]
    run17_cfg = {"name": "run17", "glossary": best["glossary"], "top_k": int(best["top_k"]),
                 "secondary": float(best["secondary"]), "gate": float(best["gate"]), "prompt": "v4"}
    configs = {"run16": RUN16_CFG, "run17": run17_cfg}
    (OUT_DIR / "configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print("\nRun 16 config:", RUN16_CFG)
    print("Run 17 config (chosen on dev):", run17_cfg)
    print("\nTop dev settings:")
    print(ok.sort_values(["hit_rate", "mrr", "avg_k"], ascending=[False, False, True]).head(8).to_string(index=False))

    # ---- apply both configs to every set, cache messages for generation
    summary = []
    for cname, cfg in configs.items():
        for sname, qs in sets.items():
            cmap = candidates[cfg["glossary"]][sname]
            m = policy_metrics(cmap, qs, cfg["top_k"], cfg["secondary"], cfg["gate"])
            summary.append({"config": cname, "set": sname, **m})
            if sname == "dev":
                continue
            items = []
            for r in qs.itertuples():
                cands = cmap[r.id]
                used = apply_policy(cands, cfg["top_k"], cfg["secondary"], cfg["gate"])
                gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip()}
                items.append({
                    "id": r.id, "type": r.type, "in_scope": int(r.in_scope), "question": r.question,
                    "reference_answer": r.reference_answer, "gold_pages": r.gold_pages,
                    "gold_source": r.gold_source,
                    "retrieval_s": cands[0]["retrieval_s"] if cands else 0.0,
                    "top_score": cands[0]["score"] if cands else -1.0,
                    "used": used,
                    "relevant_flags": [is_relevant(h, gp, r.gold_source) for h in used]
                    if int(r.in_scope) else [],
                    "messages": build_messages(r.question, used, cfg["prompt"]) if used else None,
                    "prompt_version": cfg["prompt"],
                })
            (OUT_DIR / f"cached_{cname}_{sname}.json").write_text(json.dumps(items, ensure_ascii=False),
                                                                   encoding="utf-8")
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "retrieval_summary.csv", index=False)
    print("\n=== RETRIEVAL + GATE SUMMARY (in-scope metrics; oos_refused on out-of-scope) ===")
    print(summary.to_string(index=False))


# ------------------------------------------------------------------ stage 2: generation
def load_model(model_id, mode):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    if mode == "4bit":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb,
                                                     device_map="auto", dtype=torch.bfloat16)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16)
    model.eval()
    return tok, model


def strip_thinking(text):
    return re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", text, flags=re.S).strip()


def generate_stream(tok, model, messages, max_new_tokens=512):
    from transformers import TextIteratorStreamer
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        prompt = tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        prompt = tok.apply_chat_template(messages, **kwargs)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    in_tok = int(enc["input_ids"].shape[1])
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    t0, first_t, pieces = time.perf_counter(), None, []
    th = Thread(target=model.generate, kwargs=dict(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                                   pad_token_id=tok.pad_token_id, streamer=streamer))
    th.start()
    for p in streamer:
        if first_t is None and p:
            first_t = time.perf_counter()
        pieces.append(p)
    th.join()
    lat = time.perf_counter() - t0
    text = strip_thinking("".join(pieces))
    out_tok = len(tok.encode(text, add_special_tokens=False))
    return text, {"latency_s": round(lat, 3), "ttft_s": round((first_t or t0 + lat) - t0, 3),
                  "gen_tok_per_s": round(out_tok / lat, 2) if lat else 0.0,
                  "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}


def stage_generate(model_key, plan):
    import torch
    label, model_id, stem, mode = MODELS[model_key]
    todo = [(c, s) for c, s in (p.split(":") for p in plan)
            if not (OUT_DIR / f"{s}_{c}_{stem}_raw.csv").exists()]
    if not todo:
        print(f"{label}: all plan items already generated, skipping.")
        return
    print(f"\n=== STAGE 2 ({RUN_NAME}): {label} ({model_id}, {mode}) on {todo} ===", flush=True)
    tok, model = load_model(model_id, mode)
    for cname, sname in todo:
        items = json.loads((OUT_DIR / f"cached_{cname}_{sname}.json").read_text(encoding="utf-8"))
        rows = []
        for it in items:
            used = it["used"]
            if not used:
                ans, refused = REFUSAL, True
                m = {"latency_s": it["retrieval_s"], "ttft_s": None, "gen_tok_per_s": None,
                     "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            else:
                ans, m = generate_stream(tok, model, it["messages"], CONFIG["max_new_tokens"])
                refused = is_refusal(ans)
            sv = ev.validate_source_citations(ans, used, refused=refused)
            print(f"  [{cname}/{sname}] {it['id']} K={len(used)} ref={refused} | {ans[:70]!r}", flush=True)
            rows.append({
                "id": it["id"], "config": cname, "set": sname, "model": label, "model_id": model_id,
                "type": it["type"], "in_scope": it["in_scope"], "question": it["question"],
                "reference_answer": it["reference_answer"], "gold_pages": it["gold_pages"],
                "gold_source": it["gold_source"], "answer": ans, "refused": refused,
                **m, "top_score": it["top_score"], "k_used": len(used),
                "retrieved_sources": " | ".join(h["source_doc"] for h in used),
                "used_pages": " | ".join(h["pages"] for h in used),
                "relevant_flags": it["relevant_flags"],
                "context": rag_mod.format_context(used) if used else "",
                "used_contexts_json": json.dumps([h["text"] for h in used], ensure_ascii=False),
                "prompt_version": it["prompt_version"],
                "source_citation_valid": sv["source_citation_valid"],
                "wrong_source_citations": ";".join(sv["wrong_source_citations"]),
                "unsupported_page_citations": ";".join(sv["unsupported_page_citations"]),
                "missing_citation": sv["missing_citation"],
                "n_words": len(re.findall(r"\w+", ev_strip(ans))),
            })
        pd.DataFrame(rows).to_csv(OUT_DIR / f"{sname}_{cname}_{stem}_raw.csv", index=False)
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    clear_hf_cache(model_id)


def ev_strip(text):
    return re.sub(r"\((?:CPG|India NCVBDC 2023)[^)]*\)", "", str(text))


def clear_hf_cache(model_id):
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    target = hub / ("models--" + model_id.replace("/", "--"))
    if target.exists() and os.environ.get("DENGUIDE_KEEP_HF_CACHE") != "1":
        shutil.rmtree(target, ignore_errors=True)
        print(f"Cleared HF cache: {target}", flush=True)


# ------------------------------------------------------------------ stage 3: scoring
JUDGE_PROMPT = """You are an independent clinical RAG evaluator grading a dengue primary-care assistant.
Score the assistant's answer against the reference answer and the retrieved excerpts.

Question: {question}
In-scope (1=yes, 0=out-of-scope): {in_scope}
Reference answer: {reference_answer}
Retrieved excerpts:
{context}

Assistant answer:
{answer}

Return ONLY a single JSON object with keys:
{{"correctness": 1-5, "completeness": 1-5, "relevance": 1-5, "coherence": 1-5, "hallucination_free": 1-5,
  "ragas_faithfulness": 0.0-1.0, "ragas_response_relevancy": 0.0-1.0, "ragas_context_precision": 0.0-1.0,
  "ragas_context_recall": 0.0-1.0, "ragas_factual_correctness": 0.0-1.0, "rationale": "one brief sentence"}}
Rules:
- If in_scope=1 and the assistant refused, correctness and completeness are 1.
- If in_scope=0 and the assistant properly refused, give 5 on all 1-5 metrics and 1.0 on faithfulness,
  response_relevancy and factual_correctness (0.0 on context_precision/context_recall).
- If in_scope=0 and the assistant answered anyway, correctness is 1.
- Return valid JSON only, no markdown fences."""


def parse_json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except Exception:
        return {}


def stage_score(device, models, plan):
    import torch
    from src.metrics_rubric import build_rubric_summary_table, compute_rouge_df, compute_semantic_df
    print(f"\n=== STAGE 3 ({RUN_NAME}): scoring (ROUGE, BERTScore, E5 cosine, Phi-4 judge) ===", flush=True)
    jt, jm = load_model(CONFIG.get("judge_model", "microsoft/Phi-4"), "4bit")
    gen_rows, rubric = [], []
    for mk in models:
        label, _, stem, _ = MODELS[mk]
        for p in plan:
            cname, sname = p.split(":")
            raw = OUT_DIR / f"{sname}_{cname}_{stem}_raw.csv"
            if not raw.exists():
                print(f"  missing {raw.name}, skipped")
                continue
            df = compute_rouge_df(pd.read_csv(raw))
            df = compute_semantic_df(df, embed_model=None, sim_model="intfloat/multilingual-e5-base", device=device)
            js = []
            for r in df.itertuples():
                prompt = JUDGE_PROMPT.format(question=r.question, in_scope=r.in_scope,
                                             reference_answer=r.reference_answer,
                                             context=str(r.context if isinstance(r.context, str) else "")[:3500]
                                             or "(none - gated refusal)", answer=r.answer)
                txt = jt.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
                enc = jt(txt, return_tensors="pt").to(jm.device)
                with torch.no_grad():
                    out = jm.generate(**enc, max_new_tokens=220, do_sample=False, pad_token_id=jt.pad_token_id)
                o = parse_json_obj(jt.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))
                js.append({f"judge_{k}": o.get(k, np.nan) for k in
                           ["correctness", "completeness", "relevance", "coherence", "hallucination_free"]}
                          | {k: o.get(k, np.nan) for k in
                             ["ragas_faithfulness", "ragas_response_relevancy", "ragas_context_precision",
                              "ragas_context_recall", "ragas_factual_correctness"]}
                          | {"judge_rationale": o.get("rationale", "")})
            df = pd.concat([df.reset_index(drop=True), pd.DataFrame(js)], axis=1)
            df.to_csv(OUT_DIR / f"{sname}_{cname}_{stem}_scored.csv", index=False)
            print(f"  scored {label} {cname}/{sname}", flush=True)

            d = df.copy()
            d["relevant_flags"] = d["relevant_flags"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
            rs = build_rubric_summary_table({label: d}).iloc[0].to_dict()
            rubric.append({"config": cname, "set": sname, **rs})

            ins, oos = df[df.in_scope == 1], df[df.in_scope == 0]
            ans_in = ins[~ins.refused.astype(bool)]
            gen_rows.append({
                "model": label, "config": cname, "set": sname,
                "in_scope_answered": round(1 - ins.refused.astype(bool).mean(), 3),
                "oos_refused": round(oos.refused.astype(bool).mean(), 3) if len(oos) else np.nan,
                "judge_correctness_in_scope": round(ins.judge_correctness.astype(float).mean(), 2),
                "judge_completeness_in_scope": round(ins.judge_completeness.astype(float).mean(), 2),
                "judge_halluc_free_answered": round(ans_in.judge_hallucination_free.astype(float).mean(), 2),
                "citation_valid_answered": round(ans_in.source_citation_valid.astype(bool).mean(), 3),
                "bertscore_f1_in_scope": round(ins.bertscore_f1.mean(), 3),
                "rouge1_in_scope": round(ins.rouge1_f1.mean(), 3),
                "avg_words_answered": round(ans_in.n_words.mean(), 1),
            })
    pd.DataFrame(rubric).to_csv(OUT_DIR / "rubric_summary_by_config_set.csv", index=False)
    g = pd.DataFrame(gen_rows)
    g.to_csv(OUT_DIR / "generalization_summary.csv", index=False)
    print("\n=== GENERALIZATION SUMMARY ===")
    print(g.to_string(index=False))


# ------------------------------------------------------------------ main
def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "retrieval", "select", "gen_qwen", "gen_gemma26", "gen_llama33", "score"])
    ap.add_argument("--models", default="qwen,gemma26,llama33")
    ap.add_argument("--plan", default=",".join(DEFAULT_PLAN))
    ap.add_argument("--out-name", default=RUN_NAME)
    a = ap.parse_args()
    OUT_DIR = REPO_DIR / "runs" / a.out_name
    models = [m for m in a.models.split(",") if m]
    plan = [p for p in a.plan.split(",") if p]

    if a.stage == "all":
        base = [sys.executable, __file__, "--out-name", a.out_name, "--models", a.models, "--plan", a.plan]
        for st in ["retrieval"] + [f"gen_{m}" for m in models] + ["score"]:
            subprocess.run(base + ["--stage", st], check=True)
        return

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.stage == "retrieval":
        stage_retrieval(device)
    elif a.stage == "select":   # re-run selection from saved candidates (no GPU needed)
        cands = json.loads((OUT_DIR / "candidates.json").read_text(encoding="utf-8"))
        select_and_cache(cands, {n: load_set(n) for n in SETS})
    elif a.stage.startswith("gen_"):
        stage_generate(a.stage[4:], plan)
    elif a.stage == "score":
        stage_score(device, models, plan)


if __name__ == "__main__":
    main()
