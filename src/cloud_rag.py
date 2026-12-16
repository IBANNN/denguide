"""
Lightweight NumPy + HF Inference API retriever for Streamlit Community Cloud (~120 MB RAM).
Uses precomputed BGE-M3 chunk vectors when HF feature_extraction is available, and falls back
seamlessly to calibrated BM25 over the same 187-chunk corpus + Filipino glossary.
"""
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
from huggingface_hub import InferenceClient

from src.config import CONFIG, REPO_DIR, resolve_source_meta

REFUSAL = "Not covered by the DOH Dengue CPG (2023)."
PROMPT_VERSION = "v3.6"   # v3.6: understand messy wording; refuse only when the topic is absent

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
6. Understand the question: users may type with typos, jumbled word order, short forms or Taglish. Work out what they mean, and answer if the excerpts contain the answer, even when the excerpts use different words.
7. Out-of-Scope Refusal: Only if the asked topic, drug, herb, or condition is not covered in the excerpts, reply ONLY with: Not covered by the DOH Dengue CPG (2023)."""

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

STOPWORDS = {
    "a", "an", "and", "ang", "are", "as", "at", "be", "by", "can", "dapat", "do", "does",
    "for", "from", "how", "in", "is", "it", "kailan", "may", "ng", "of", "on", "or",
    "pasyenteng", "sa", "should", "that", "the", "to", "what", "when", "which", "who", "with",
}

VECTORS_PATH = REPO_DIR / "data" / "processed" / "chunks_2docs_bge_m3.npz"


def normalize_query(q):
    low = q.lower()
    extras = [eng for fil, eng in FILIPINO_CLINICAL_GLOSSARY.items() if fil in low]
    return f"{q} ({', '.join(extras)})" if extras else q


def _tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1 and t not in STOPWORDS]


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


class OnnxReranker:
    """
    The pipeline's cross-encoder (BAAI/bge-reranker-v2-m3) as an int8 ONNX model on CPU, so the
    cloud app can rerank without PyTorch or a GPU. Scores are sigmoid outputs (0 to 1), the same
    scale as sentence-transformers CrossEncoder, so the pipeline's gates (0.35, 0.95) apply.
    """

    def __init__(self, model_path=None, tokenizer_path=None, max_length=None, threads=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        if model_path is None or tokenizer_path is None:
            from huggingface_hub import hf_hub_download
            repo = CONFIG["cloud_reranker_repo"]
            model_path = model_path or hf_hub_download(repo, CONFIG["cloud_reranker_file"])
            tokenizer_path = tokenizer_path or hf_hub_download(repo, "tokenizer.json")
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.tok.enable_truncation(max_length or CONFIG.get("reranker_max_length", 512))
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.sess.get_inputs()}

    def predict(self, pairs, batch_size=1):
        # One pair at a time: no padding. On CPU this is about 2x faster than batches of 8, and
        # the int8 scores sit closer to the full-precision model (padding shifts int8 scores).
        scores = []
        for i in range(0, len(pairs), batch_size):
            enc = self.tok.encode_batch([tuple(p) for p in pairs[i:i + batch_size]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            logits = self.sess.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0].reshape(-1)
            scores.extend((1.0 / (1.0 + np.exp(-logits))).tolist())
        return np.asarray(scores, dtype=np.float32)


class CloudDenguideRAG:
    def __init__(self, chunks, embeddings, token=None, llm=None, source_policy=None, top_k=None, sim_cutoff=None,
                 reranker=None):
        self.chunks = chunks
        self.embeddings = embeddings
        self.token = token or os.environ.get("HF_TOKEN")
        self.llm = llm
        self.source_policy = source_policy or CONFIG.get("source_policy", "supporting_labeled")
        self.top_k = top_k or CONFIG.get("top_k", 2)
        self.sim_cutoff = sim_cutoff if sim_cutoff is not None else CONFIG.get("sim_cutoff", 0.61)
        self.keyword_floor = CONFIG.get("keyword_floor", 0.45)
        self.context_k = CONFIG.get("app_context_k", 4)
        self.supporting_k = CONFIG.get("app_supporting_k", 2)
        self.last_used = []            # pieces behind the final answer (DOH or India, never both)
        self.last_mode = None          # "dense" or "keyword", shown in the app
        self.reranker = reranker       # OnnxReranker or None
        self.candidate_k = CONFIG.get("candidate_k", 10)
        self.supporting_candidates = CONFIG.get("supporting_candidates", 4)
        self.reranker_cutoff = CONFIG.get("reranker_cutoff", 0.35)
        self.secondary_cutoff = CONFIG.get("secondary_reranker_cutoff", 0.95)
        self._client = InferenceClient(model=CONFIG["embed_model"], token=self.token) if self.token else None
        self._doc_tfs = [Counter(_tokenize(c["text"])) for c in chunks]
        self._doc_lens = [sum(tf.values()) or 1 for tf in self._doc_tfs]
        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)
        self._df = Counter()
        for tf in self._doc_tfs:
            for term in tf:
                self._df[term] += 1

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
            raise RuntimeError("HF_TOKEN missing")
        raw = self._client.feature_extraction(normalize_query(text))
        vec = np.asarray(raw, dtype=np.float32)
        if vec.ndim > 1:
            vec = vec.reshape(-1, vec.shape[-1])[0]
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def _bm25_scores(self, question):
        q_terms = _tokenize(normalize_query(question))
        n_docs = len(self.chunks)
        scores = np.zeros(n_docs, dtype=np.float32)
        if not q_terms:
            return scores
        k1, b = 1.5, 0.75
        for i, tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[i]
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                df = self._df[t]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
            scores[i] = s
        # Normalize to [0, 1] using a smooth saturation scale (BM25 >= 6.0 -> >= 0.61)
        return scores / (scores + 6.5)

    def retrieve(self, question, k=None, search_query=None):
        """
        Stage 1: rank chunks for the original question and, when given, the rewritten question
        (each chunk keeps its best score). Dense and keyword ranks are fused when dense vectors
        are available; otherwise keyword only.
        Stage 2 (with a reranker): the top candidate_k DOH and top supporting_candidates India
        pieces are rescored by the cross-encoder against the rewritten question (or the original).
        """
        queries = [question] + ([search_query] if search_query and search_query != question else [])
        kw = np.max([self._bm25_scores(q) for q in queries], axis=0)
        try:
            dense = np.max([self.embeddings @ self._embed_query(q) for q in queries], axis=0)
            self.last_mode = "dense"
        except Exception:
            dense = None
            self.last_mode = "keyword"
        if dense is not None:
            rrf = np.zeros(len(self.chunks), dtype=np.float64)
            for sc in (dense, kw):
                ranks = np.empty(len(sc), dtype=np.int64)
                ranks[np.argsort(-sc)] = np.arange(len(sc))
                rrf += 1.0 / (60 + ranks)
            order, scores = np.argsort(-rrf), dense
        else:
            order, scores = np.argsort(-kw), kw
        hits = [self._hit(int(i), float(scores[int(i)])) for i in order]
        if self.reranker is None:
            return hits[: k or (self.context_k + self.supporting_k + 2)]
        cands = ([h for h in hits if _is_primary(h)][: self.candidate_k]
                 + [h for h in hits if not _is_primary(h)][: self.supporting_candidates])
        rerank_query = search_query or question
        ce = self.reranker.predict([(rerank_query, h["text"]) for h in cands])
        for h, c in zip(cands, ce):
            h["first_stage_score"], h["score"] = h["score"], round(float(c), 4)
            h["reranked"] = True
        cands.sort(key=lambda h: h["score"], reverse=True)
        return cands[:k] if k else cands

    def _hit(self, i, score):
        c = self.chunks[i]
        meta = resolve_source_meta(c.get("source_id") or c.get("source_doc") or "doh_cpg_2023")
        return {
            "chunk_id": c["chunk_id"],
            "text": c["text"],
            "pages": c.get("pages", ""),
            "source_id": meta["source_id"],
            "source_doc": meta["source_doc"],
            "source_role": meta["source_role"],
            "jurisdiction": meta["jurisdiction"],
            "score": score,
            "search_mode": self.last_mode,
        }

    def needs_rewrite(self, hits):
        """
        Should the answer model restate the question before the search?
        rewrite_skip_score None (default): always. The reranker is overconfident on messy wording:
        it scored 0.97 to 0.99 on short or casual dev questions whose right page ranked 3rd to 7th.
        rewrite_skip_score a number: only when the best DOH piece scores below it. DOH pieces
        decide, since DOH answers come first. Without a reranker there is no confidence signal.
        """
        skip = CONFIG.get("rewrite_skip_score")
        if skip is None or not hits or not hits[0].get("reranked"):
            return True
        return max((h["score"] for h in hits if _is_primary(h)), default=0.0) < skip

    def relevant(self, hits):
        """
        With the reranker (Run 16 rules): the gate is the reranker cutoff (0.35). Each source keeps
        its best piece plus a second one only when it scores >= 0.95 (Adaptive K in [1, 2]).
        Without it: a low floor that only blocks unrelated text, then up to context_k DOH pieces.
        The answer model makes the final call (prompt rule 7).
        """
        if not hits:
            return []
        if hits[0].get("reranked"):
            def adaptive(pieces):
                pieces = [h for h in pieces if h["score"] >= self.reranker_cutoff]
                return pieces[:1] + [h for h in pieces[1:self.top_k] if h["score"] >= self.secondary_cutoff]
            primary = adaptive([h for h in hits if _is_primary(h)])
            supporting = adaptive([h for h in hits if not _is_primary(h)])[: self.supporting_k]
        else:
            floor = self.sim_cutoff if self.last_mode == "dense" else self.keyword_floor
            if max(h["score"] for h in hits) < floor:
                return []
            primary = [h for h in hits if _is_primary(h)][: self.context_k]
            supporting = [h for h in hits if not _is_primary(h)][: self.supporting_k]
        if self.source_policy == "primary_required":
            return primary
        return primary + supporting

    def stream_answer(self, question, used_hits):
        """
        DOH first. The model never sees DOH and India pieces in one prompt, so it cannot credit
        India guidance to the DOH CPG. India pieces are used only when the DOH pieces do not
        answer, with the labeled "Not covered by the Philippine DOH ..." opening (rule 2).
        """
        self.last_used = list(used_hits)
        if not used_hits:
            yield REFUSAL
            return
        primary = [h for h in used_hits if _is_primary(h)]
        supporting = [h for h in used_hits if not _is_primary(h)]
        if not primary or not supporting:
            yield from self.llm.stream(build_messages(question, primary or supporting))
            return
        self.last_used = primary
        pieces = iter(self.llm.stream(build_messages(question, primary)))
        buf = ""
        for piece in pieces:
            buf += piece
            head = buf.strip().strip('"').lower()
            # Hold the text while it can still be a plain refusal ("Not covered by the ...").
            if not (_REFUSAL_HEAD.startswith(head) or head.startswith(_REFUSAL_HEAD)) or len(head) >= _REFUSAL_MAX:
                yield buf                  # a real DOH answer: stream the rest as it comes
                yield from pieces
                return
        if not is_refusal_text(buf):
            yield buf
            return
        self.last_used = supporting
        yield from self.llm.stream(build_messages(question, supporting))


def _is_primary(hit):
    return str(hit.get("source_role", "primary")).lower() == "primary"


_REFUSAL_HEAD = "not covered by the"
_REFUSAL_MAX = 90


def is_refusal_text(text):
    """
    True for a plain refusal: "Not covered by the DOH Dengue CPG (2023)." and short variants such
    as "Not covered by the Philippine DOH Dengue CPG (2023)." Not for the labeled India-guidance
    answer, which is longer.
    """
    t = (text or "").strip().strip('"').lower()
    return t.startswith(_REFUSAL_HEAD) and "cpg" in t and len(t) < _REFUSAL_MAX


def load_cloud_store():
    chunks_path = Path(CONFIG["chunks_2docs_path"])
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    vecs = np.load(VECTORS_PATH)["embeddings"].astype(np.float32)
    assert len(chunks) == vecs.shape[0], f"Mismatch: {len(chunks)} chunks vs {vecs.shape[0]} vectors"
    return chunks, vecs
