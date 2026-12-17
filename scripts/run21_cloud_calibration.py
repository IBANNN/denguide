"""
Run 21: re-calibrate the live Streamlit Cloud retrieval settings (no new models).

Step 1 (GPU/HF access, e.g. Colab):  --stage dump   -> runs/Run21_cloud_calibration/dense_top10.csv
Step 2 (CPU):                        --stage tune   -> sweep on the TUNE sets, select by the fixed rule,
                                                        then report once on the TEST sets.

Policy searched (same shape as the live CloudDenguideRAG.relevant, plus an optional relative cut):
  refuse if top cosine < cutoff; else send the top K chunks, dropping rank>=2 chunks whose score is
  more than `delta` below the top score (delta=None -> keep all K).

Pre-registered selection rule (written before looking at TEST results):
  among settings with precision >= 0.60 AND out-of-scope refused >= 10/14 on the tune sets
  (the live app's own tune-set refusal level), pick the highest hit rate;
  ties -> higher MRR, then smaller K, then larger delta (None counts as largest), then higher cutoff.
TUNE = dev_v3 + stress_v1.1.   TEST = stress_v2 + stress_v3_taglish (used once).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "runs" / "Run21_cloud_calibration"
TUNE = {"dev_v3": "eval/dev/dev_questions_v3.csv", "stress_v1.1": "eval/stress/stress_questions_v1_1.csv"}
TEST = {"stress_v2": "eval/stress/stress_questions_v2.csv", "stress_v3_taglish": "eval/stress/stress_questions_v3_taglish.csv"}
SOURCE_ID = {"DOH CPG 2023": "doh_cpg_2023", "India NCVBDC 2023": "india_ncvbdc_2023"}
LIVE = {"cutoff": 0.61, "k": 2, "delta": None}

FILIPINO_CLINICAL_GLOSSARY = {  # verbatim from deploy/streamlit-cloud src/cloud_rag.py
    "i-admit": "hospital admission criteria", "ma-admit": "hospital admission criteria",
    "ospital": "hospital admission", "lagnat": "fever", "dugo": "bleeding hemorrhage",
    "tubig": "oral rehydration fluid", "tawa-tawa": "tawa-tawa Euphorbia hirta herbal",
    "papaya": "Carica papaya leaf extract herbal", "lamok": "mosquito repellent prevention",
    "buntis": "pregnant pregnancy", "bata": "pediatric children",
    "platelet": "platelet count thrombocytopenia",
}


def normalize_query(q):
    low = q.lower()
    extras = [eng for fil, eng in FILIPINO_CLINICAL_GLOSSARY.items() if fil in low]
    return f"{q} ({', '.join(extras)})" if extras else q


def load_chunks(cd):
    chunks = [json.loads(l) for l in (cd / "runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl").open() if l.strip()]
    vecs = np.load(cd / "data/processed/chunks_2docs_bge_m3.npz")["embeddings"].astype(np.float32)
    assert len(chunks) == len(vecs)
    return chunks, vecs


def stage_dump(cd):
    from sentence_transformers import SentenceTransformer
    chunks, vecs = load_chunks(cd)
    model = SentenceTransformer("BAAI/bge-m3")
    rows = []
    for name, path in {**TUNE, **TEST}.items():
        qs = pd.read_csv(REPO / path)
        E = model.encode([normalize_query(q) for q in qs.question], normalize_embeddings=True, batch_size=16)
        for qid, e in zip(qs.id, E):
            s = vecs @ e
            idx = np.argsort(s)[::-1][:10]
            rows.append({"set": name, "id": qid, "top10": " ".join(f"{i}:{s[i]:.4f}" for i in idx)})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "dense_top10.csv", index=False)
    print("wrote", len(rows))


def policy(cands, cutoff, k, delta):
    if not cands or cands[0][1] < cutoff:
        return []
    top = cands[:k]
    if delta is None:
        return top
    return [top[0]] + [c for c in top[1:] if c[1] >= top[0][1] - delta]


def metrics(qs, cand_map, chunks, cutoff, k, delta):
    prec, hit, mrr, ks, kept, ref = [], [], [], [], [], []
    for r in qs.itertuples():
        used = policy(cand_map[(r.set, r.id)], cutoff, k, delta)
        if int(r.in_scope) == 0:
            ref.append(not used)
            continue
        gp = {p.strip().lower() for p in str(r.gold_pages).split(";") if p.strip()}
        gs = r.gold_source if isinstance(r.gold_source, str) else ""
        flags = []
        for i, _ in used:
            c = chunks[i]
            pages = {p.strip().lower() for p in str(c.get("pages", "")).split(",") if p.strip()}
            flags.append(bool(pages & gp) and (not gs or SOURCE_ID.get(c["source_doc"]) == gs))
        kept.append(bool(used)); ks.append(len(used))
        prec.append(sum(flags) / len(flags) if flags else 0.0)
        hit.append(float(any(flags)))
        mrr.append(next((1 / (j + 1) for j, f in enumerate(flags) if f), 0.0))
    return {"precision": np.mean(prec), "hit_rate": np.mean(hit), "mrr": np.mean(mrr), "avg_k": np.mean(ks),
            "in_scope_reaching_llm": np.mean(kept), "oos_refused": np.mean(ref) if ref else np.nan,
            "oos_refused_n": f"{sum(ref)}/{len(ref)}"}


def load_sets(sets):
    frames = []
    for name, path in sets.items():
        d = pd.read_csv(REPO / path); d["set"] = name; frames.append(d)
    return pd.concat(frames, ignore_index=True)


def stage_tune(cd):
    chunks, _ = load_chunks(cd)
    dump = pd.read_csv(OUT / "dense_top10.csv")
    cand_map = {(r.set, r.id): [(int(a), float(b)) for a, b in (t.split(":") for t in r.top10.split())]
                for r in dump.itertuples()}
    tune, test = load_sets(TUNE), load_sets(TEST)

    grid = []
    for cutoff in np.round(np.arange(0.50, 0.701, 0.01), 2):
        for k in (1, 2, 3, 4, 5):
            for delta in (None, 0.02, 0.04, 0.06, 0.08, 0.10):
                if k == 1 and delta is not None:
                    continue
                m = metrics(tune, cand_map, chunks, cutoff, k, delta)
                grid.append({"cutoff": cutoff, "k": k, "delta": delta, **m})
    g = pd.DataFrame(grid)
    g.round(3).to_csv(OUT / "tune_sweep.csv", index=False)

    ok = g[(g.precision >= 0.60) & (g.oos_refused >= 10 / 14 - 1e-9)].copy()
    ok["delta_rank"] = ok.delta.fillna(1.0)
    best = ok.sort_values(["hit_rate", "mrr", "k", "delta_rank", "cutoff"],
                          ascending=[False, False, True, False, False]).iloc[0]
    sel = {"cutoff": float(best.cutoff), "k": int(best.k), "delta": None if pd.isna(best.delta) else float(best.delta)}
    json.dump({"selected": sel, "live": LIVE, "rule": __doc__.split("Pre-registered")[1].split("TUNE =")[0].strip()},
              open(OUT / "selected_config.json", "w"), indent=2)

    rows = []
    for cfg_name, cfg in (("live (0.61, K2)", LIVE), ("run21", sel)):
        for sname, sets in [("TUNE dev_v3+stress_v1.1", TUNE)] + [(f"TEST {n}", {n: p}) for n, p in TEST.items()]:
            m = metrics(load_sets(sets), cand_map, chunks, cfg["cutoff"], cfg["k"], cfg["delta"])
            rows.append({"config": cfg_name, "set": sname, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 220)
    print("selected:", sel)
    print(res.to_string(index=False))
    print("\nTop 8 eligible tune settings:")
    print(ok.sort_values(["hit_rate", "mrr"], ascending=False).head(8).round(3).drop(columns="delta_rank").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dump", "tune"], required=True)
    ap.add_argument("--cloud-dir", required=True)
    a = ap.parse_args()
    (stage_dump if a.stage == "dump" else stage_tune)(Path(a.cloud_dir))
