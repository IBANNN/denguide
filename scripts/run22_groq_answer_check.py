"""
Run 22: answer-level check with Groq (CPU is enough; no GPU needed).

Question it answers: when Run 18 lets an out-of-scope question past its low gate (0.12), does the LLM
refuse it? And how often does each pipeline give a real answer to answerable questions?

Configs (each generates with the same Groq model, default "Llama 3.3 70B" = what the cloud app uses):
  live  : the deployed Streamlit Cloud retrieval (dense cosine >= 0.61, top 2, small glossary) + Prompt v3.5
  run16 : main branch reranker pipeline (gate 0.35, adaptive K<=2) + Prompt v3.5
  run18 : Run 18 pipeline (tl->en "max" query, K<=5, gate 0.12) + Prompt v4
Sets: stress_v2, stress_v3_taglish (fresh for Run 18), stress_v1_1 (fresh for Run 18; used to tune Run 21 cloud).

Groq's free tier has a daily token cap, so calls are cached in answers.jsonl and the script resumes
where it stopped. Order: out-of-scope questions first (the main question), then Taglish, then the rest.
A refusal at the gate needs no LLM call.

Colab (T4 recommended; on a CPU runtime the search step takes ~2.5 min per question):  secrets GROQ_API_KEY (required), HF_TOKEN (optional)
  python scripts/run22_groq_answer_check.py --cloud-dir /content/cloud           # retrieval + generation
  python scripts/run22_groq_answer_check.py --cloud-dir /content/cloud --report  # summary only
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = REPO / "runs" / "Run22_groq_answer_check"
SETS = {
    "stress_v2": "eval/stress/stress_questions_v2.csv",
    "stress_v3_taglish": "eval/stress/stress_questions_v3_taglish.csv",
    "stress_v1_1": "eval/stress/stress_questions_v1_1.csv",
}
CONFIGS = ["live", "run16", "run18"]


def load_questions():
    frames = []
    for name, path in SETS.items():
        d = pd.read_csv(REPO / path)
        d["set"] = name
        frames.append(d)
    q = pd.concat(frames, ignore_index=True)
    q["gold_source"] = q["gold_source"].fillna("")
    # priority: OOS first, then Taglish, then everything else
    q["prio"] = np.where(q.in_scope == 0, 0, np.where(q.type == "taglish", 1, 2))
    return q.sort_values(["prio", "set", "id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- retrieval
def retrieval_stage(q, cloud_dir):
    """Returns {config: {key: {"used": [...hits]}}} and caches to retrieval.json."""
    path = OUT / "retrieval.json"
    if path.exists():
        return json.loads(path.read_text())
    from src.index import get_embed_model, load_or_build_2docs_index
    from src.rag import build_rag, get_reranker
    from src.rag_run18 import MarianTranslator, build_rag_run18
    sys.path.insert(0, str(REPO / "scripts"))
    import eval_cloud_pipeline_run20 as cloud  # live-app logic, copied verbatim there

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading models + index on {dev} ...", flush=True)
    embed = get_embed_model(device=dev)
    index = load_or_build_2docs_index(embed)
    rr = get_reranker(device=dev)
    pipes = {"run16": build_rag(index=index, use_reranker=True, reranker=rr),
             "run18": build_rag_run18(index=index, reranker=rr, translator=MarianTranslator(device=dev))}

    chunks = [json.loads(l) for l in (Path(cloud_dir) / "runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl").open() if l.strip()]
    vecs = np.load(Path(cloud_dir) / "data/processed/chunks_2docs_bge_m3.npz")["embeddings"].astype(np.float32)
    from src.config import resolve_source_meta

    def live_used(question):
        # same BGE-M3 model object as the index (no second 2 GB copy); text embedding = no query prefix
        e = np.asarray(embed.get_text_embedding(cloud.normalize_query(question)), dtype=np.float32)
        s = vecs @ (e / max(float(np.linalg.norm(e)), 1e-12))
        idx = np.argsort(s)[::-1][:4]
        if s[idx[0]] < cloud.SIM_CUTOFF:
            return []
        out = []
        for i in idx[:cloud.TOP_K]:
            c = chunks[int(i)]
            meta = resolve_source_meta(c.get("source_doc", "DOH CPG 2023"))
            out.append({"chunk_id": c["chunk_id"], "text": c["text"], "pages": c.get("pages", ""),
                        "source_id": meta["source_id"], "source_doc": meta["source_doc"],
                        "source_role": meta["source_role"], "score": float(s[int(i)])})
        return out

    part = OUT / "retrieval_partial.json"
    res = json.loads(part.read_text()) if part.exists() else {c: {} for c in CONFIGS}
    t0 = time.time()
    for n, r in enumerate(q.itertuples(), 1):
        key = f"{r.set}|{r.id}"
        if key in res["run18"]:
            continue
        res["live"][key] = {"used": live_used(r.question)}
        for name, rag in pipes.items():
            used = rag.relevant(rag.retrieve(r.question))
            res[name][key] = {"used": [{k: h.get(k) for k in ("chunk_id", "text", "pages", "source_id", "source_doc",
                                                               "source_role", "score")} for h in used],
                              "query": getattr(rag, "last_retrieval_query", None)}
        if n % 5 == 0:
            OUT.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(res, default=float))
            print(f"retrieval {n}/{len(q)}  ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, default=float))
    return res


# ----------------------------------------------------------------------------- generation
def messages_for(config, question, used):
    if config == "run18":
        from src.rag_run18 import build_messages_v4
        return build_messages_v4(question, used)
    from src.rag import build_messages
    return build_messages(question, used)


def generation_stage(q, ret, model_name, max_calls):
    from src.groq_llm import GroqLLM
    from src.rag import REFUSAL
    llm = GroqLLM(model_name, api_key=os.environ.get("GROQ_API_KEY"))
    path = OUT / "answers.jsonl"
    done = {}
    if path.exists():
        for l in path.read_text().splitlines():
            d = json.loads(l)
            done[(d["config"], d["key"])] = d
    calls = 0
    with path.open("a") as f:
        for r in q.itertuples():
            key = f"{r.set}|{r.id}"
            for config in CONFIGS:
                if (config, key) in done:
                    continue
                used = ret[config][key]["used"]
                rec = {"config": config, "key": key, "set": r.set, "id": r.id, "type": r.type,
                       "in_scope": int(r.in_scope), "n_chunks": len(used), "model": model_name}
                if not used:
                    rec.update(answer=REFUSAL, refused_at="gate")
                else:
                    if calls >= max_calls:
                        print(f"stopped at --max-calls {max_calls}; re-run to continue")
                        return
                    for attempt in range(6):
                        try:
                            rec["answer"] = llm.generate(messages_for(config, r.question, used))
                            break
                        except RuntimeError as e:
                            msg = str(e)
                            if "429" in msg and attempt < 5:
                                wait = 20 * (attempt + 1)
                                if "per day" in msg.lower() or "tokens per day" in msg.lower():
                                    print("Groq daily limit reached; re-run tomorrow to continue.\n", msg[:200])
                                    return
                                print(f"rate limited, waiting {wait}s"); time.sleep(wait)
                                continue
                            raise
                    rec["refused_at"] = None
                    calls += 1
                    time.sleep(2.1)  # stay under ~30 requests/minute
                f.write(json.dumps(rec) + "\n"); f.flush()
                done[(config, key)] = rec
    print(f"generation complete ({calls} new calls)")


# ----------------------------------------------------------------------------- report
def report():
    from src.rag_run18 import is_refusal_v4
    a = pd.DataFrame([json.loads(l) for l in (OUT / "answers.jsonl").read_text().splitlines()])
    a["refused"] = a.answer.map(is_refusal_v4)
    a["refused_by_llm"] = a.refused & a.refused_at.isna()
    rows = []
    for (config, s), g in a.groupby(["config", "set"]):
        ins, oos = g[g.in_scope == 1], g[g.in_scope == 0]
        tag = ins[ins.type == "taglish"]
        rows.append({"config": config, "set": s,
                     "oos_n": len(oos),
                     "oos_refused_total": f"{oos.refused.sum()}/{len(oos)}",
                     "oos_refused_at_gate": int((oos.refused_at == "gate").sum()),
                     "oos_refused_by_llm": int(oos.refused_by_llm.sum()),
                     "oos_answered": int((~oos.refused).sum()),
                     "in_scope_n": len(ins),
                     "in_scope_answered": round(float((~ins.refused).mean()), 3) if len(ins) else None,
                     "taglish_answered": round(float((~tag.refused).mean()), 3) if len(tag) else None})
    rep = pd.DataFrame(rows).sort_values(["set", "config"])
    rep.to_csv(OUT / "summary.csv", index=False)
    a.drop(columns=["refused_by_llm"]).to_csv(OUT / "answers_flat.csv", index=False)
    pd.set_option("display.width", 220)
    print(rep.to_string(index=False))
    oos_answered = a[(a.in_scope == 0) & (~a.refused)]
    print("\nOut-of-scope questions that got an answer:")
    for r in oos_answered.itertuples():
        print(f"  [{r.config}] {r.key}: {str(r.answer)[:160]!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-dir", default="/content/cloud")
    ap.add_argument("--model", default="Llama 3.3 70B")
    ap.add_argument("--max-calls", type=int, default=10_000)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.report:
        if not os.environ.get("GROQ_API_KEY"):
            sys.exit("Set GROQ_API_KEY (Colab: Secrets panel, then os.environ['GROQ_API_KEY'] = userdata.get(...)).")
        q = load_questions()
        ret = retrieval_stage(q, a.cloud_dir)
        generation_stage(q, ret, a.model, a.max_calls)
    report()


if __name__ == "__main__":
    main()
