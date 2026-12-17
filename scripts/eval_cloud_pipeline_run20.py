"""
Run 20: does the LIVE Streamlit Cloud app (branch deploy/streamlit-cloud) generalize?

Re-implements CloudDenguideRAG.retrieve()/relevant() exactly (copied logic, not imported, so this
script runs without streamlit or the HF Inference API) and scores it on the tuning set and on the
fresh held-out sets.

Two retrieval paths, both used by the live app:
  dense : BGE-M3 query embedding of normalize_query(q) @ precomputed chunk vectors (normal path)
  bm25  : the BM25 fallback the app uses when the HF Inference API call fails
Gate: top score >= 0.61, keep top 2 (no adaptive K), source_policy supporting_labeled.

Usage:
  python scripts/eval_cloud_pipeline_run20.py --cloud-dir /tmp/cloud --mode bm25
  python scripts/eval_cloud_pipeline_run20.py --cloud-dir /content/cloud --mode dense   # needs a GPU/HF access
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "Run20_cloud_app_generalization"

SETS = {
    "dev_v3 (tuned on)": "eval/dev/dev_questions_v3.csv",
    "unseen_old (leaky)": "eval/unseen/unseen_50_from_run16.csv",
    "stress_v1.1 (fresh)": "eval/stress/stress_questions_v1_1.csv",
    "stress_v2 (fresh)": "eval/stress/stress_questions_v2.csv",
    "stress_v3_taglish (fresh)": "eval/stress/stress_questions_v3_taglish.csv",
}

# ---- copied verbatim from deploy/streamlit-cloud src/cloud_rag.py -------------------------
FILIPINO_CLINICAL_GLOSSARY = {
    "i-admit": "hospital admission criteria", "ma-admit": "hospital admission criteria",
    "ospital": "hospital admission", "lagnat": "fever", "dugo": "bleeding hemorrhage",
    "tubig": "oral rehydration fluid", "tawa-tawa": "tawa-tawa Euphorbia hirta herbal",
    "papaya": "Carica papaya leaf extract herbal", "lamok": "mosquito repellent prevention",
    "buntis": "pregnant pregnancy", "bata": "pediatric children",
    "platelet": "platelet count thrombocytopenia",
}
STOPWORDS = {
    "a", "an", "and", "ang", "are", "as", "at", "be", "by", "can", "dapat", "do", "does",
    "for", "from", "how", "in", "is", "it", "kailan", "may", "ng", "of", "on", "or",
    "pasyenteng", "sa", "should", "that", "the", "to", "what", "when", "which", "who", "with",
}
SOURCE_ID = {"DOH CPG 2023": "doh_cpg_2023", "India NCVBDC 2023": "india_ncvbdc_2023"}
TOP_K, SIM_CUTOFF, RETRIEVE_N = 2, 0.61, 4


def normalize_query(q):
    low = q.lower()
    extras = [eng for fil, eng in FILIPINO_CLINICAL_GLOSSARY.items() if fil in low]
    return f"{q} ({', '.join(extras)})" if extras else q


def _tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1 and t not in STOPWORDS]


class BM25:
    def __init__(self, chunks):
        self.tfs = [Counter(_tokenize(c["text"])) for c in chunks]
        self.lens = [sum(tf.values()) or 1 for tf in self.tfs]
        self.avgdl = sum(self.lens) / len(self.lens)
        self.df = Counter(t for tf in self.tfs for t in tf)
        self.n = len(chunks)

    def scores(self, q):
        terms = _tokenize(normalize_query(q))
        s = np.zeros(self.n, dtype=np.float32)
        k1, b = 1.5, 0.75
        for i, tf in enumerate(self.tfs):
            v = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    idf = math.log((self.n - self.df[t] + 0.5) / (self.df[t] + 0.5) + 1.0)
                    v += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * self.lens[i] / self.avgdl))
            s[i] = v
        return s / (s + 6.5)
# --------------------------------------------------------------------------------------------


def is_relevant(hit, gold_pages, gold_source):
    pages = {p.strip().lower() for p in str(hit["pages"]).split(",") if p.strip()}
    return bool(pages & gold_pages) and (not gold_source or hit["source_id"] == gold_source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-dir", required=True, help="extracted deploy/streamlit-cloud tree")
    ap.add_argument("--mode", choices=["dense", "bm25"], required=True)
    args = ap.parse_args()
    cd = Path(args.cloud_dir)
    chunks = [json.loads(l) for l in (cd / "runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl").open() if l.strip()]
    vecs = np.load(cd / "data/processed/chunks_2docs_bge_m3.npz")["embeddings"].astype(np.float32)
    assert len(chunks) == len(vecs)

    if args.mode == "dense":
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-m3")
        score_fn = lambda q: vecs @ model.encode(normalize_query(q), normalize_embeddings=True)
    else:
        bm = BM25(chunks)
        score_fn = bm.scores

    OUT.mkdir(parents=True, exist_ok=True)
    summary, per_q = [], []
    for name, path in SETS.items():
        qs = pd.read_csv(REPO / path)
        for r in qs.itertuples():
            s = score_fn(r.question)
            idx = np.argsort(s)[::-1][:RETRIEVE_N]
            hits = [{"pages": chunks[i].get("pages", ""), "source_id": SOURCE_ID.get(chunks[i]["source_doc"], "doh_cpg_2023"),
                     "score": float(s[i])} for i in idx]
            used = hits[:TOP_K] if hits[0]["score"] >= SIM_CUTOFF else []
            gs = getattr(r, "gold_source", "")
            gs = gs if isinstance(gs, str) else ""
            gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip() and p != "nan"}
            flags = [is_relevant(h, gp, gs) for h in used]
            any4 = any(is_relevant(h, gp, gs) for h in hits)  # right chunk in top 4 before the gate
            per_q.append({"set": name, "id": r.id, "type": r.type, "in_scope": int(r.in_scope),
                          "top_score": round(hits[0]["score"], 3), "passed_gate": bool(used),
                          "hit": bool(any(flags)), "hit_top4_pre_gate": any4,
                          "top_pages": "|".join(f"{h['source_id'][:3]}:{h['pages']}" for h in hits[:TOP_K]),
                          "question": r.question})
    df = pd.DataFrame(per_q)
    for name, g in df.groupby("set", sort=False):
        ins, oos = g[g.in_scope == 1], g[g.in_scope == 0]
        summary.append({"set": name, "n_in": len(ins), "n_oos": len(oos),
                        "hit_rate": round(ins.hit.mean(), 3),
                        "in_scope_reaching_llm": round(ins.passed_gate.mean(), 3),
                        "right_chunk_in_top4_ignoring_gate": round(ins.hit_top4_pre_gate.mean(), 3),
                        "oos_refused": round((~oos.passed_gate).mean(), 3) if len(oos) else None})
    sm = pd.DataFrame(summary)
    by_type = (df[df.in_scope == 1].groupby(["set", "type"], sort=False)
               .agg(n=("hit", "size"), hit_rate=("hit", "mean"), reaching_llm=("passed_gate", "mean")).round(3).reset_index())
    sm.to_csv(OUT / f"summary_{args.mode}.csv", index=False)
    by_type.to_csv(OUT / f"by_type_{args.mode}.csv", index=False)
    df.to_csv(OUT / f"per_question_{args.mode}.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"== mode: {args.mode} ==")
    print(sm.to_string(index=False))
    print(by_type.to_string(index=False))


if __name__ == "__main__":
    main()
