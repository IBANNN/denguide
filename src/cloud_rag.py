"""
Lightweight NumPy + HF Inference API retriever for Streamlit Community Cloud (~120 MB RAM).
Uses precomputed BGE-M3 chunk vectors (data/processed/chunks_2docs_bge_m3.npz) and exact Prompt v3.5.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
from huggingface_hub import InferenceClient

from src.config import CONFIG, REPO_DIR, resolve_source_meta

REFUSAL = "Not covered by the DOH Dengue CPG (2023)."
PROMPT_VERSION = "v3.5"

SYSTEM_PROMPT = """You are Denguide, a clinical guideline lookup assistant for Filipino primary care doctors.
Answer ONLY from the provided dengue guideline excerpts. Follow these rules strictly:
1. Direct & Concise: Write 1 to 2 clear sentences (aim for <= 40 words). For yes/no clinical questions, open directly with "Yes," or "No,".
2. Source-Accurate Citations: End every clinical claim with its exact printed page citation matching the excerpt header:
   - Use (CPG p. X) or (CPG pp. X, Y) ONLY for excerpts labeled "Philippine DOH CPG 2023 [PRIMARY]".
   - Use (India NCVBDC 2023, p. X) ONLY for excerpts labeled "India NCVBDC 2023 [SUPPORTING]".
   - NEVER cite an India NCVBDC excerpt as "(CPG p. ...)".
   - If ONLY supporting (India NCVBDC) excerpts are provided and no Philippine DOH CPG excerpt is present, begin with: "Not covered by the Philippine DOH Dengue CPG (2023); supporting guidance from India NCVBDC (2023) states..."
3. Third Person & Exact Modality: Write in third person ("The CPG recommends...", "The CPG suggests against..."). Keep the exact strength and GRADE certainty of evidence when stated.
4. Exact Numbers: Preserve exact percentages, confidence intervals, cutoffs, and dosing figures from the excerpts.
5. Language: Answer strictly in English (even if the query is in Filipino/Taglish), using clear medical terminology.
6. Out-of-Scope Refusal: If the asked topic, drug, herb, or condition is not covered in the excerpts, reply ONLY with: Not covered by the DOH Dengue CPG (2023)."""

FILIPINO_CLINICAL_GLOSSARY = {
    "i-admit": "hospital admission criteria",
    "ma-admit": "hospital admission criteria",
    "ospital": "hospital admission",
    "lagnat": "fever",
    "dugo": "bleeding hemorrhage",
    "tubig": "oral rehydration fluid",
    "tawa-tawa": "tawa-tawa Euphorbia hirta herbal",
    "papaya": "Carica papaya leaf extract herbal",
    "lamok": "mosquito repellent prevention",
    "buntis": "pregnant pregnancy",
    "bata": "pediatric children",
    "platelet": "platelet count thrombocytopenia",
}

VECTORS_PATH = REPO_DIR / "data" / "processed" / "chunks_2docs_bge_m3.npz"


def normalize_query(q):
    low = q.lower()
    extras = [eng for fil, eng in FILIPINO_CLINICAL_GLOSSARY.items() if fil in low]
    return f"{q} ({', '.join(extras)})" if extras else q


def format_context(hits):
    blocks = []
    for i, h in enumerate(hits, 1):
        role = str(h.get("source_role", "primary")).upper()
        src = h.get("source_doc", "Philippine DOH CPG 2023")
        pages = str(h.get("pages", "")).replace(",", ", ")
        blocks.append(f"[Excerpt {i} | {src} [{role}] | p. {pages}]\n{h['text']}")
    return "\n\n".join(blocks)


def build_messages(question, used_hits):
    has_primary = any(str(h.get("source_role", "primary")).lower() == "primary" for h in used_hits)
    note = ""
    if not has_primary:
        note = (
            "\n\nNOTE: No Philippine DOH CPG excerpt matched; only supporting India NCVBDC excerpts are provided. "
            "Begin with the required supporting-guidance disclaimer and cite ONLY as (India NCVBDC 2023, p. X)."
        )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n{format_context(used_hits)}{note}\n\nQuestion: {question}"},
    ]


class CloudDenguideRAG:
    def __init__(self, chunks, embeddings, token=None, llm=None, source_policy=None, top_k=None, sim_cutoff=None):
        self.chunks = chunks
        self.embeddings = embeddings  # float32 L2-normalized (N, 1024)
        self.token = token or os.environ.get("HF_TOKEN")
        self.llm = llm
        self.source_policy = source_policy or CONFIG.get("source_policy", "supporting_labeled")
        self.top_k = top_k or CONFIG.get("top_k", 2)
        self.sim_cutoff = sim_cutoff if sim_cutoff is not None else CONFIG.get("sim_cutoff", 0.61)
        self._client = InferenceClient(model=CONFIG["embed_model"], token=self.token) if self.token else None

    @staticmethod
    def validate(question):
        q = (question or "").strip()
        if not q:
            return "Please enter a question about dengue guidelines."
        if len(q) > 1000:
            return "Question is too long (maximum 1000 characters)."
        return None

    def _embed_query(self, text):
        if self._client is None:
            raise RuntimeError("HF_TOKEN is required in Streamlit Secrets for cloud query embedding.")
        raw = self._client.feature_extraction(normalize_query(text))
        vec = np.asarray(raw, dtype=np.float32)
        if vec.ndim > 1:
            vec = vec.reshape(-1, vec.shape[-1])[0]
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def retrieve(self, question, k=None):
        top_n = k or max(self.top_k, 4)
        q_vec = self._embed_query(question)
        scores = self.embeddings @ q_vec
        idx = np.argsort(scores)[::-1][:top_n]
        hits = []
        for i in idx:
            c = self.chunks[int(i)]
            meta = resolve_source_meta(c.get("source_id") or c.get("source_doc") or "doh_cpg_2023")
            hits.append({
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "pages": c.get("pages", ""),
                "source_id": meta["source_id"],
                "source_doc": meta["source_doc"],
                "source_role": meta["source_role"],
                "jurisdiction": meta["jurisdiction"],
                "score": float(scores[int(i)]),
            })
        return hits

    def relevant(self, hits):
        if not hits or hits[0]["score"] < self.sim_cutoff:
            return []
        kept = hits[: self.top_k]
        if self.source_policy == "primary_required":
            kept = [h for h in kept if str(h.get("source_role", "primary")).lower() == "primary"]
        return kept

    def stream_answer(self, question, used_hits):
        if not used_hits:
            yield REFUSAL
            return
        yield from self.llm.stream(build_messages(question, used_hits))


def load_cloud_store():
    chunks_path = Path(CONFIG["chunks_2docs_path"])
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    vecs = np.load(VECTORS_PATH)["embeddings"].astype(np.float32)
    assert len(chunks) == vecs.shape[0], f"Mismatch: {len(chunks)} chunks vs {vecs.shape[0]} vectors"
    return chunks, vecs
