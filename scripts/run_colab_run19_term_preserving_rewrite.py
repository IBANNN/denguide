"""
Run 19 (Medical-term-preserving query rewrite for Filipino/Taglish)
===================================================================

Run 18 showed translated-query retrieval lets far more Taglish questions through the gate, but the
Marian translator (opus-mt-tl-en) garbles key clinical words: "i-admit" -> "wear them", "tawa-tawa" ->
"laugh", "famotidine" -> "metaidine". Run 19 compares rewriters for the retrieval query only
(the LLM still answers the original question):

  marian   Helsinki-NLP/opus-mt-tl-en (Run 18)
  qwen3b   Qwen/Qwen2.5-3B-Instruct (fp16) with a term-preserving rewrite instruction
  qwen7b   Qwen/Qwen2.5-7B-Instruct (4-bit NF4) with the same instruction

Each rewriter is used in mode "max" (original + rewrite, reranker score = max) and "mt" (rewrite only),
plus "orig" (no rewrite). The rewrite instruction has no examples, so no evaluation vocabulary leaks in.

Data honesty:
  * Selection set ("tune") = dev_v3 + stress_v1 (both already used in Runs 17-18).
  * stress_v2: its Taglish translation errors were inspected in Run 18, so it is no longer clean for
    translation decisions; reported for comparison only.
  * stress_v3_taglish (32 new: 24 Taglish answerable + 8 OOS) is the clean test for Run 19.

Selection rule (fixed before any stress_v3 result): on the tune set, highest hit rate with precision@K >= 0.60;
ties -> higher MRR -> smaller avg K -> simpler variant (orig, marian, qwen3b, qwen7b; max before mt).
The gate is tuned on the tune set per variant with src.evaluate.tune_cutoff.

Usage (Colab, T4 is enough for this stage):
  PYTHONPATH=. python scripts/run_colab_run19_term_preserving_rewrite.py --stage retrieval
  PYTHONPATH=. python scripts/run_colab_run19_term_preserving_rewrite.py --stage gen_qwen   # G4/A100
  PYTHONPATH=. python scripts/run_colab_run19_term_preserving_rewrite.py --stage score
"""
import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.run_colab_run17_generalization as R17
import scripts.run_colab_run18_language_neutral_gate as R18
from src import evaluate as ev
from src import rag as rag_mod
from src.config import CONFIG, REPO_DIR, resolve_source_meta

RUN_NAME = "Run19_term_preserving_rewrite"
OUT_DIR = REPO_DIR / "runs" / RUN_NAME
SETS = {
    "dev_v3": R18.SETS["dev_v3"],
    "stress_v1": R18.SETS["stress_v1"],
    "stress_v2": R18.SETS["stress_v2"],
    "stress_v3": REPO_DIR / "eval" / "stress" / "stress_questions_v3_taglish.csv",
    "unseen_old": R18.SETS["unseen_old"],
}
TUNE_SETS = ["dev_v3", "stress_v1"]
DEFAULT_PLAN = ["run19:stress_v3", "run18:stress_v3", "run16:stress_v3", "run19:stress_v2"]

REWRITERS = {
    "marian": {"kind": "marian", "model": R18.MT_MODEL},
    "qwen3b": {"kind": "llm", "model": "Qwen/Qwen2.5-3B-Instruct", "mode": "fp16"},
    "qwen7b": {"kind": "llm", "model": "Qwen/Qwen2.5-7B-Instruct", "mode": "4bit"},
}
REWRITE_INSTRUCTION = (
    "Rewrite the user's Filipino or Taglish question about dengue as one clear English question for a "
    "medical guideline search engine. Keep every drug name, laboratory test, symptom, and local plant or "
    "remedy name exactly as written, and add its English or scientific name in parentheses when you know it. "
    "Do not answer the question. Output only the English question."
)
VARIANT_RANK = {"orig": 0}
for i, w in enumerate(["marian", "qwen3b", "qwen7b"]):
    VARIANT_RANK[f"{w}_max"] = 1 + 2 * i
    VARIANT_RANK[f"{w}_mt"] = 2 + 2 * i

RUN16_CFG = R18.RUN16_CFG
RUN18_CFG = {"name": "run18", "variant": "marian_max", "top_k": 5, "secondary": 0.95, "gate": 0.12, "prompt": "v4"}


def load_set(name):
    df = ev.load_questions(SETS[name])
    if "gold_source" not in df.columns:
        df["gold_source"] = ""
    df["gold_source"] = df["gold_source"].fillna("")
    return df


# ------------------------------------------------------------------ rewriting
def rewrite_all(questions, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
    out = {}
    for name, spec in REWRITERS.items():
        t0 = time.perf_counter()
        res = {}
        if spec["kind"] == "marian":
            tok = AutoTokenizer.from_pretrained(spec["model"])
            model = AutoModelForSeq2SeqLM.from_pretrained(spec["model"]).to(device).eval()
            for q in questions:
                enc = tok([q], return_tensors="pt", truncation=True, max_length=256).to(device)
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=128, num_beams=4)
                res[q] = tok.decode(o[0], skip_special_tokens=True).strip()
        else:
            tok = AutoTokenizer.from_pretrained(spec["model"])
            kw = {"device_map": "auto", "dtype": torch.float16}
            if spec["mode"] == "4bit":
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(spec["model"], **kw).eval()
            for q in questions:
                msgs = [{"role": "system", "content": REWRITE_INSTRUCTION}, {"role": "user", "content": q}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = tok(prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    o = model.generate(**enc, max_new_tokens=80, do_sample=False,
                                       pad_token_id=tok.pad_token_id or tok.eos_token_id)
                txt = tok.decode(o[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                res[q] = txt.splitlines()[0].strip().strip('"') if txt else q
        out[name] = res
        print(f"  rewriter {name}: {len(res)} questions in {time.perf_counter() - t0:.1f}s", flush=True)
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------ stage 1
def stage_retrieval(device):
    import chromadb
    from llama_index.core import Document, StorageContext, VectorStoreIndex
    from llama_index.vector_stores.chroma import ChromaVectorStore
    from src.index import get_embed_model, score_to_cosine

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\n=== STAGE 1 ({RUN_NAME}) ===", flush=True)
    sets = {n: load_set(n) for n in SETS}
    fil_qs = sorted({q for qs in sets.values() for q in qs.question if R18.is_filipino(q)})
    rewrites = rewrite_all(fil_qs, device)
    (OUT_DIR / "rewrites.json").write_text(json.dumps(rewrites, ensure_ascii=False, indent=1), encoding="utf-8")
    side = pd.DataFrame({"question": fil_qs, **{k: [v[q] for q in fil_qs] for k, v in rewrites.items()}})
    side.to_csv(OUT_DIR / "rewrites_side_by_side.csv", index=False)
    print("\nRewrite examples (tune-set questions only):")
    tune_q = {q for s in TUNE_SETS for q in sets[s].question}
    for q in [q for q in fil_qs if q in tune_q][:8]:
        print(f"  {q}\n" + "".join(f"    {k:7s}-> {rewrites[k][q]}\n" for k in rewrites))

    chunks = [json.loads(l) for l in R17.CHUNKS_2DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    embed_model = get_embed_model(device=device)
    reranker = rag_mod.get_reranker(device=device)
    tmp_dir = Path(tempfile.mkdtemp(prefix="chroma_run19_"))
    try:
        client = chromadb.PersistentClient(path=str(tmp_dir))
        col = client.get_or_create_collection("denguide_2docs", configuration={"hnsw": {"space": "cosine"}})
        sc = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=col))
        docs = []
        for c in chunks:
            sm = resolve_source_meta(c.get("source_doc", "DOH CPG 2023"))
            docs.append(Document(id_=str(c["chunk_id"]), text=c["text"], metadata={
                "source_id": sm["source_id"], "source_doc": sm["source_doc"], "source_role": sm["source_role"],
                "jurisdiction": sm["jurisdiction"], "pages": c["pages"], "section": c.get("section", ""),
                "chapter": c.get("chapter", "")}))
        index = VectorStoreIndex.from_documents(docs, storage_context=sc, embed_model=embed_model, show_progress=True)
        retriever = index.as_retriever(similarity_top_k=CONFIG.get("candidate_k", 10))
        dense_cache, ce_cache = {}, {}

        def dense(q):
            if q not in dense_cache:
                hits = {}
                for n in retriever.retrieve(q):
                    m = n.node.metadata
                    hits[n.node.node_id] = {
                        "chunk_id": n.node.node_id, "source_id": m.get("source_id"), "source_doc": m.get("source_doc"),
                        "source_role": m.get("source_role"), "jurisdiction": m.get("jurisdiction"),
                        "pages": str(m.get("pages", "")), "section": m.get("section", ""),
                        "text": n.node.get_content(), "dense_score": round(score_to_cosine(n.score), 4)}
                dense_cache[q] = hits
            return {k: dict(v) for k, v in dense_cache[q].items()}

        def ce(q, hit):
            key = (q, hit["chunk_id"])
            if key not in ce_cache:
                ce_cache[key] = float(reranker.predict([(q, hit["text"])])[0])
            return ce_cache[key]

        def ranked(queries, hits):
            hl = list(hits.values())
            todo = [(q, h) for q in queries for h in hl if (q, h["chunk_id"]) not in ce_cache]
            if todo:
                for (q, h), s in zip(todo, reranker.predict([(q, h["text"]) for q, h in todo])):
                    ce_cache[(q, h["chunk_id"])] = float(s)
            for h in hl:
                h["score"] = round(max(ce(q, h) for q in queries), 4)
            return sorted(hl, key=lambda h: h["score"], reverse=True)

        variants = ["run16_gloss", "orig"] + [f"{w}_{m}" for w in REWRITERS for m in ("max", "mt")]
        cands = {v: {s: {} for s in sets} for v in variants}
        for sname, qs in sets.items():
            for r in qs.itertuples():
                q = r.question
                qg = R18.normalize_run16(q)
                cands["run16_gloss"][sname][r.id] = ranked([qg], dense(qg))
                base = ranked([q], dense(q))
                cands["orig"][sname][r.id] = base
                for w in REWRITERS:
                    qt = rewrites[w].get(q, q) if R18.is_filipino(q) else q
                    if qt == q:
                        cands[f"{w}_max"][sname][r.id] = cands[f"{w}_mt"][sname][r.id] = base
                        continue
                    cands[f"{w}_mt"][sname][r.id] = ranked([qt], dense(qt))
                    cands[f"{w}_max"][sname][r.id] = ranked([q, qt], {**dense(q), **dense(qt)})
            print(f"  retrieved set={sname} n={len(qs)}", flush=True)
        (OUT_DIR / "candidates.json").write_text(json.dumps(cands, ensure_ascii=False), encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    select_and_cache(cands, sets, rewrites)


def select_and_cache(cands, sets, rewrites):
    tune = pd.concat([sets[s] for s in TUNE_SETS], ignore_index=True)
    tune_map = lambda v: {**cands[v][TUNE_SETS[0]], **cands[v][TUNE_SETS[1]]}
    sweep = []
    for v in [v for v in cands if v != "run16_gloss"]:
        cmap = tune_map(v)
        table = pd.DataFrame([{"in_scope": int(r.in_scope), "top_score": cmap[r.id][0]["score"] if cmap[r.id] else -1.0}
                              for r in tune.itertuples()])
        gate, _ = ev.tune_cutoff(table, grid=R17.GATE_GRID)
        for k in R17.K_GRID:
            for sec in R17.SEC_GRID:
                if k == 1 and sec != R17.SEC_GRID[0]:
                    continue
                m = R17.policy_metrics(cmap, tune, k, sec, gate)
                tg = tune[tune["type"] == "taglish"]
                mt = R17.policy_metrics(cmap, tg, k, sec, gate)
                sweep.append({"variant": v, "top_k": k, "secondary": sec, "gate": gate, **m,
                              "taglish_hit": mt["hit_rate"], "taglish_kept": mt["in_scope_kept"]})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(OUT_DIR / "tune_selection_sweep.csv", index=False)
    ok = sweep[sweep["precision"] >= R17.PRECISION_FLOOR].copy()
    if ok.empty:
        ok = sweep.copy()
    ok["vrank"] = ok["variant"].map(VARIANT_RANK)
    best = ok.sort_values(["hit_rate", "mrr", "avg_k", "vrank"], ascending=[False, False, True, True]).iloc[0]
    run19 = {"name": "run19", "variant": best["variant"], "top_k": int(best["top_k"]),
             "secondary": float(best["secondary"]), "gate": float(best["gate"]), "prompt": "v4"}
    configs = {"run16": RUN16_CFG, "run18": RUN18_CFG, "run19": run19}
    (OUT_DIR / "configs.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    print("\nConfigs:", json.dumps(configs, indent=1))
    print("\nBest tune-set setting per variant:")
    print(ok.sort_values(["hit_rate", "mrr", "avg_k"], ascending=[False, False, True])
          .groupby("variant").head(1).to_string(index=False))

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
            if sname in TUNE_SETS:
                continue
            rw = cfg["variant"].split("_")[0]
            items = []
            for r in qs.itertuples():
                cl = cmap[r.id]
                used = R17.apply_policy(cl, cfg["top_k"], cfg["secondary"], cfg["gate"])
                gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip()}
                items.append({
                    "id": r.id, "type": r.type, "in_scope": int(r.in_scope), "question": r.question,
                    "reference_answer": r.reference_answer, "gold_pages": r.gold_pages, "gold_source": r.gold_source,
                    "retrieval_query": rewrites.get(rw, {}).get(r.question, r.question),
                    "retrieval_s": 0.0, "top_score": cl[0]["score"] if cl else -1.0, "used": used,
                    "relevant_flags": [R17.is_relevant(h, gp, r.gold_source) for h in used] if int(r.in_scope) else [],
                    "messages": R17.build_messages(r.question, used, cfg["prompt"]) if used else None,
                    "prompt_version": cfg["prompt"]})
            (OUT_DIR / f"cached_{cname}_{sname}.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT_DIR / "retrieval_summary.csv", index=False)
    bt = pd.DataFrame(by_type)
    bt.to_csv(OUT_DIR / "retrieval_by_type.csv", index=False)
    print("\n=== RETRIEVAL + GATE SUMMARY ===")
    print(summary.to_string(index=False))
    print("\n=== by type, stress_v3 and stress_v2 ===")
    print(bt[bt["set"].isin(["stress_v3", "stress_v2"])][["config", "set", "type", "n", "hit_rate",
                                                           "in_scope_kept", "oos_refused"]].to_string(index=False))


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
    R17.OUT_DIR = OUT_DIR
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
        rw = json.loads((OUT_DIR / "rewrites.json").read_text(encoding="utf-8"))
        select_and_cache(cands, {n: load_set(n) for n in SETS}, rw)
    elif a.stage.startswith("gen_"):
        R17.stage_generate(a.stage[4:], plan)
    elif a.stage == "score":
        R17.stage_score(device, models, plan)


if __name__ == "__main__":
    main()
