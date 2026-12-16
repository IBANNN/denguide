"""
Run 18 (Language-neutral retrieval gate + relabelled dev + second fresh stress set)
==================================================================================

Run 17 showed that retrieval ranking generalizes (stress hit@3 0.90) but the reranker-score
refusal gate does not: bge-reranker-v2-m3 gives Filipino/Taglish questions very low scores even
when the right chunk is ranked first, so half the Taglish questions were refused before the LLM.
Run 17's gate (0.77) was also pushed up by stale dev labels (d13, d33, d38, d39 are answerable
from the India NCVBDC chunks added in Run 15).

What Run 18 changes (no edits to src/; Run 17 generation/scoring code is reused as-is):
  * Dev v3 (eval/dev/dev_questions_v3.csv): d13, d33, d38, d39 relabelled in-scope (India supporting).
    The original dev file is unchanged.
  * Query translation for retrieval only: questions detected as Filipino/Taglish (>= 2 common
    Tagalog function words) are translated to English with Helsinki-NLP/opus-mt-tl-en before the
    dense search and the reranker. The LLM still receives the original question.
  * Three query modes, chosen on dev v3 by the same fixed rule as Run 17:
      orig  original question (Run 17 "none")
      mt    translated question for Filipino/Taglish, original otherwise
      max   union of dense candidates for both; reranker score = max(score(orig), score(mt))
  * Sets: dev_v3 (selection only) · stress_v1 (v1.1; used for the Run 17 diagnosis, so no longer
    clean) · stress_v2 (54 new held-out questions, the clean test) · unseen_old (contaminated).
  * Configs compared: run16 (frozen), run17 (frozen Run 17 choice), run18 (chosen on dev v3).

Selection rule (fixed before any stress_v2 result): highest dev hit rate with dev precision@K >= 0.60;
ties -> higher MRR -> smaller avg K -> query mode orig, then max, then mt.

Usage (Colab):
  PYTHONPATH=. python scripts/run_colab_run18_language_neutral_gate.py --stage retrieval   # T4 is enough
  PYTHONPATH=. python scripts/run_colab_run18_language_neutral_gate.py --stage gen_qwen
  PYTHONPATH=. python scripts/run_colab_run18_language_neutral_gate.py --stage score
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.run_colab_run17_generalization as R17
from src import evaluate as ev
from src import rag as rag_mod
from src.config import CONFIG, REPO_DIR, resolve_source_meta

RUN_NAME = "Run18_language_neutral_gate"
OUT_DIR = REPO_DIR / "runs" / RUN_NAME
CHUNKS_2DOCS = R17.CHUNKS_2DOCS

SETS = {
    "dev_v3": REPO_DIR / "eval" / "dev" / "dev_questions_v3.csv",
    "stress_v1": REPO_DIR / "eval" / "stress" / "stress_questions_v1_1.csv",
    "stress_v2": REPO_DIR / "eval" / "stress" / "stress_questions_v2.csv",
    "unseen_old": REPO_DIR / "eval" / "unseen" / "unseen_50_from_run16.csv",
}
DEFAULT_PLAN = ["run18:stress_v2", "run16:stress_v2", "run18:stress_v1", "run18:unseen_old"]
MT_MODEL = "Helsinki-NLP/opus-mt-tl-en"

# Common Tagalog function words (general language, not taken from any evaluation question).
TAGALOG_WORDS = {
    "ang", "ng", "nang", "ba", "po", "na", "sa", "mga", "si", "ni", "ko", "mo", "niya", "kung", "yung",
    "ano", "anong", "pwede", "puwede", "kailangan", "dapat", "lang", "para", "hindi", "oo", "siya",
    "ito", "iyan", "yan", "kapag", "kasi", "pero", "naman", "talaga", "daw", "raw", "din", "rin",
    "ako", "ka", "natin", "namin", "nila", "kayo", "sila", "kanya", "kelan", "kailan", "paano",
    "bakit", "ilang", "gaano", "magkano", "may", "wala", "meron", "ay", "nasa", "pag", "ganito",
}

RUN16_CFG = {"name": "run16", "variant": "run16_gloss", "top_k": 2, "secondary": 0.95, "gate": 0.35,
             "prompt": "v3.5"}
RUN17_CFG = {"name": "run17", "variant": "orig", "top_k": 3, "secondary": 0.95, "gate": 0.77, "prompt": "v4"}
MODE_RANK = {"orig": 0, "max": 1, "mt": 2}


def is_filipino(q):
    toks = re.findall(r"[a-zA-Z\-]+", q.lower())
    return sum(t in TAGALOG_WORDS for t in toks) >= 2


def load_set(name):
    df = ev.load_questions(SETS[name])
    if "gold_source" not in df.columns:
        df["gold_source"] = ""
    df["gold_source"] = df["gold_source"].fillna("")
    return df


# ------------------------------------------------------------------ stage 1
def stage_retrieval(device):
    import chromadb
    from llama_index.core import Document, StorageContext, VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from src.index import get_embed_model, score_to_cosine

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 1 ({RUN_NAME}) ===", flush=True)
    sets = {n: load_set(n) for n in SETS}

    # ---- translation (retrieval only)
    mt_tok = AutoTokenizer.from_pretrained(MT_MODEL)
    mt_model = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL).to(device).eval()

    def translate(text):
        import torch
        enc = mt_tok([text], return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.no_grad():
            out = mt_model.generate(**enc, max_new_tokens=128, num_beams=4)
        return mt_tok.decode(out[0], skip_special_tokens=True)
    translations = {}
    for sname, qs in sets.items():
        for r in qs.itertuples():
            if is_filipino(r.question):
                out = translate(r.question)
                translations[r.question] = out
    (OUT_DIR / "translations.json").write_text(json.dumps(translations, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
    print(f"Translated {len(translations)} Filipino/Taglish questions. Examples:")
    for q, t in list(translations.items())[:8]:
        print(f"  {q}\n    -> {t}")

    chunks = [json.loads(l) for l in CHUNKS_2DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    embed_model = get_embed_model(device=device)
    reranker = rag_mod.get_reranker(device=device)
    tmp_dir = Path(tempfile.mkdtemp(prefix="chroma_run18_"))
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

        def dense(q):
            hits = {}
            for n in retriever.retrieve(q):
                m = n.node.metadata
                hits[n.node.node_id] = {
                    "chunk_id": n.node.node_id, "source_id": m.get("source_id"),
                    "source_doc": m.get("source_doc"), "source_role": m.get("source_role"),
                    "jurisdiction": m.get("jurisdiction"), "pages": str(m.get("pages", "")),
                    "section": m.get("section", ""), "text": n.node.get_content(),
                    "dense_score": round(score_to_cosine(n.score), 4),
                }
            return hits

        def rerank(queries, hits):
            hl = list(hits.values())
            best = np.full(len(hl), -1e9)
            for q in queries:
                s = reranker.predict([(q, h["text"]) for h in hl]) if hl else []
                best = np.maximum(best, np.asarray(s, dtype=float))
            for h, s in zip(hl, best):
                h["score"] = round(float(s), 4)
            return sorted(hl, key=lambda h: h["score"], reverse=True)

        variants = {"run16_gloss": {}, "orig": {}, "mt": {}, "max": {}}
        for v in variants:
            for sname in sets:
                variants[v][sname] = {}
        for sname, qs in sets.items():
            for r in qs.itertuples():
                t0 = time.perf_counter()
                q, qt = r.question, translations.get(r.question, r.question)
                qg = normalize_run16(q)
                variants["run16_gloss"][sname][r.id] = rerank([qg], dense(qg))
                h_orig = dense(q)
                variants["orig"][sname][r.id] = rerank([q], dict(h_orig))
                h_mt = dense(qt) if qt != q else h_orig
                variants["mt"][sname][r.id] = rerank([qt], dict(h_mt))
                variants["max"][sname][r.id] = rerank(list(dict.fromkeys([q, qt])), {**h_orig, **h_mt})
                dt = round(time.perf_counter() - t0, 3)
                for v in variants:
                    for h in variants[v][sname][r.id]:
                        h["retrieval_s"] = dt
            print(f"  retrieved set={sname} n={len(qs)}", flush=True)
        (OUT_DIR / "candidates.json").write_text(json.dumps(variants, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    select_and_cache(variants, sets, translations)


def normalize_run16(q):
    return R17.normalize(q, R17.GLOSSARY_RUN16)


def select_and_cache(cands, sets, translations):
    dev = sets["dev_v3"]
    sweep = []
    for v in ["orig", "mt", "max"]:
        cmap = cands[v]["dev_v3"]
        table = pd.DataFrame([{"in_scope": int(r.in_scope),
                               "top_score": cmap[r.id][0]["score"] if cmap[r.id] else -1.0}
                              for r in dev.itertuples()])
        gate, _ = ev.tune_cutoff(table, grid=R17.GATE_GRID)
        for k in R17.K_GRID:
            for sec in R17.SEC_GRID:
                if k == 1 and sec != R17.SEC_GRID[0]:
                    continue
                m = R17.policy_metrics(cmap, dev, k, sec, gate)
                sweep.append({"variant": v, "top_k": k, "secondary": sec, "gate": gate, **m})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT_DIR / "dev_selection_sweep.csv", index=False)
    ok = sweep[sweep["precision"] >= R17.PRECISION_FLOOR].copy()
    if ok.empty:
        ok = sweep.copy()
    ok["mode_rank"] = ok["variant"].map(MODE_RANK)
    best = ok.sort_values(["hit_rate", "mrr", "avg_k", "mode_rank"], ascending=[False, False, True, True]).iloc[0]
    run18 = {"name": "run18", "variant": best["variant"], "top_k": int(best["top_k"]),
             "secondary": float(best["secondary"]), "gate": float(best["gate"]), "prompt": "v4"}
    configs = {"run16": RUN16_CFG, "run17": RUN17_CFG, "run18": run18}
    (OUT_DIR / "configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print("\nConfigs:", json.dumps(configs, indent=1))
    print("\nTop dev_v3 settings:")
    print(ok.sort_values(["hit_rate", "mrr", "avg_k"], ascending=[False, False, True]).head(10).to_string(index=False))

    summary, by_type = [], []
    for cname, cfg in configs.items():
        for sname, qs in sets.items():
            cmap = cands[cfg["variant"]][sname]
            summary.append({"config": cname, "set": sname,
                            **R17.policy_metrics(cmap, qs, cfg["top_k"], cfg["secondary"], cfg["gate"])})
            for t in sorted(qs["type"].unique()):
                sub = qs[qs["type"] == t]
                by_type.append({"config": cname, "set": sname, "type": t, "n": len(sub),
                                **R17.policy_metrics(cmap, sub, cfg["top_k"], cfg["secondary"], cfg["gate"])})
            if sname == "dev_v3":
                continue
            items = []
            for r in qs.itertuples():
                cl = cmap[r.id]
                used = R17.apply_policy(cl, cfg["top_k"], cfg["secondary"], cfg["gate"])
                gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip()}
                items.append({
                    "id": r.id, "type": r.type, "in_scope": int(r.in_scope), "question": r.question,
                    "reference_answer": r.reference_answer, "gold_pages": r.gold_pages,
                    "gold_source": r.gold_source, "retrieval_query": translations.get(r.question, r.question)
                    if cfg["variant"] in ("mt", "max") else r.question,
                    "retrieval_s": cl[0]["retrieval_s"] if cl else 0.0,
                    "top_score": cl[0]["score"] if cl else -1.0, "used": used,
                    "relevant_flags": [R17.is_relevant(h, gp, r.gold_source) for h in used]
                    if int(r.in_scope) else [],
                    "messages": R17.build_messages(r.question, used, cfg["prompt"]) if used else None,
                    "prompt_version": cfg["prompt"],
                })
            (OUT_DIR / f"cached_{cname}_{sname}.json").write_text(json.dumps(items, ensure_ascii=False),
                                                                   encoding="utf-8")
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "retrieval_summary.csv", index=False)
    pd.DataFrame(by_type).to_csv(OUT_DIR / "retrieval_by_type.csv", index=False)
    print("\n=== RETRIEVAL + GATE SUMMARY ===")
    print(summary.to_string(index=False))
    bt = pd.DataFrame(by_type)
    print("\n=== stress_v2 by question type (in_scope_kept = answerable questions that pass the gate) ===")
    print(bt[bt["set"] == "stress_v2"].pivot_table(index="type", columns="config",
                                                   values=["in_scope_kept", "hit_rate", "oos_refused"]).round(3))


# ------------------------------------------------------------------ main
def main():
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="retrieval",
                    choices=["all", "retrieval", "select", "gen_qwen", "gen_gemma26", "gen_llama33", "score"])
    ap.add_argument("--models", default="qwen,gemma26,llama33")
    ap.add_argument("--plan", default=",".join(DEFAULT_PLAN))
    ap.add_argument("--out-name", default=RUN_NAME)
    a = ap.parse_args()
    OUT_DIR = REPO_DIR / "runs" / a.out_name
    R17.OUT_DIR = OUT_DIR                     # reuse Run 17 generation and scoring on Run 18 caches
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
    elif a.stage == "select":
        cands = json.loads((OUT_DIR / "candidates.json").read_text(encoding="utf-8"))
        tr = json.loads((OUT_DIR / "translations.json").read_text(encoding="utf-8"))
        select_and_cache(cands, {n: load_set(n) for n in SETS}, tr)
    elif a.stage.startswith("gen_"):
        R17.stage_generate(a.stage[4:], plan)
    elif a.stage == "score":
        R17.stage_score(device, models, plan)


if __name__ == "__main__":
    main()
