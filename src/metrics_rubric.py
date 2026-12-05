"""
Six-category rubric evaluator for Denguide (AI 3 Machine Project):
  01 Retrieval performance (Precision@K, Recall@K, F1@K, MRR, nDCG@K + relevant chunk IDs)
  02 Lexical similarity (ROUGE-1/2/L F1)
  03 Semantic similarity (BERTScore P/R/F1 + BGE-M3 Cosine similarity)
  04 RAGAS evaluation (Faithfulness, Response relevancy, Context precision/recall, Factual correctness)
  05 LLM-as-a-Judge (Correctness, Completeness, Relevance, Coherence, Hallucination-free: 1-5)
  06 Computational efficiency (Latency, Generation speed tok/s, TTFT, Token consumption)
"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG
from .evaluate import _gold, retrieval_metrics

CITE_RE = re.compile(r"\(CPG\s+p\.?\s*[^)]+\)", re.IGNORECASE)

RUBRIC_TARGETS = {
    "precision@K": ">= 0.60",
    "recall@K": ">= 0.80",
    "f1@K": ">= 0.65",
    "mrr": ">= 0.70",
    "rouge1_f1": ">= 0.40",
    "rouge2_f1": ">= 0.20",
    "rougeL_f1": ">= 0.35",
    "bertscore_p": ">= 0.80",
    "bertscore_r": ">= 0.80",
    "bertscore_f1": ">= 0.80",
    "cosine_sim": ">= 0.75",
    "ragas_faithfulness": ">= 0.80",
    "ragas_response_relevancy": ">= 0.80",
    "ragas_context_precision": ">= 0.70",
    "ragas_context_recall": ">= 0.80",
    "ragas_factual_correctness": ">= 0.80",
    "judge_correctness": ">= 4.0/5",
    "judge_completeness": ">= 4.0/5",
    "judge_relevance": ">= 4.0/5",
    "judge_coherence": ">= 4.0/5",
    "judge_hallucination_free": ">= 4.0/5",
    "latency_s_mean": "<= 15.0 s",
    "gen_tok_per_s_mean": ">= 5.0 tok/s",
    "ttft_s_mean": "<= 3.0 s",
    "total_tokens_mean": "Report actual",
}

JUDGE_RUBRIC_PROMPT = """You are an independent clinical NLP evaluator scoring a dengue primary-care RAG chatbot.
Evaluate the candidate answer against the user question, retrieved DOH CPG 2023 excerpts, and validated reference answer.

Score each dimension from 1 (very poor) to 5 (excellent):
- correctness: Factual accuracy compared to the reference answer and guideline excerpts (for out-of-scope questions, a clean refusal = 5).
- completeness: Covers the key recommendation, qualifiers, and certainty/strength stated in the reference answer.
- relevance: Directly addresses the user question without off-topic filler.
- coherence: Clear, well-structured, concise, and matches the user's language (English for English questions; Taglish for Taglish questions).
- hallucination_free: Contains zero unsupported claims, fabricated doses, or citations not present in the excerpts (5 = completely grounded).

Return ONLY valid JSON with keys:
{{"correctness": int, "completeness": int, "relevance": int, "coherence": int, "hallucination_free": int, "rationale": str}}

Question: {question}
In-scope: {in_scope}
Reference answer: {reference_answer}
Retrieved excerpts:
{context}
Candidate answer:
{answer}
"""


def strip_citations(text):
    """Remove inline (CPG p. X) tags before lexical/semantic comparison against reference answers."""
    return re.sub(r"\s+", " ", CITE_RE.sub("", str(text or ""))).strip()


def attach_relevant_chunk_ids(df, chunks_path):
    """Map each query's gold_pages to exact chunk_ids in chunks.jsonl (per rubric checklist)."""
    chunks = [
        json.loads(line)
        for line in Path(chunks_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    out = df.copy()
    mapped = []
    for r in out.itertuples():
        if int(r.in_scope) == 0:
            mapped.append("")
            continue
        gp = _gold(getattr(r, "gold_pages", ""))
        cids = [
            c["chunk_id"]
            for c in chunks
            if gp & {p.strip().lower() for p in str(c.get("pages", "")).split(",") if p.strip()}
        ]
        mapped.append(" | ".join(cids))
    out["relevant_chunk_ids"] = mapped
    return out


# ---------------------------------------------------------------- Cat 02: Lexical (ROUGE)
def compute_rouge_df(df, strip_cites=True):
    """Compute per-query ROUGE-1, ROUGE-2, and ROUGE-L F1 against reference_answer."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1, r2, rl = [], [], []
    for row in df.itertuples():
        ref = str(row.reference_answer or "").strip()
        cand = strip_citations(row.answer) if strip_cites else str(row.answer or "").strip()
        scores = scorer.score(ref, cand)
        r1.append(round(scores["rouge1"].fmeasure, 4))
        r2.append(round(scores["rouge2"].fmeasure, 4))
        rl.append(round(scores["rougeL"].fmeasure, 4))
    out = df.copy()
    out["rouge1_f1"] = r1
    out["rouge2_f1"] = r2
    out["rougeL_f1"] = rl
    return out


# ---------------------------------------------------------------- Cat 03: Semantic (BERTScore + Cosine)
def compute_semantic_df(df, embed_model=None, bert_model="xlm-roberta-base", sim_model="intfloat/multilingual-e5-base", strip_cites=True, device=None):
    """Compute per-query BERTScore (P/R/F1) and BGE-M3 Cosine similarity."""
    from bert_score import score as bert_score_fn

    refs = [str(x or "").strip() for x in df["reference_answer"]]
    cands = [strip_citations(x) if strip_cites else str(x or "").strip() for x in df["answer"]]

    P, R, F1 = bert_score_fn(cands, refs, model_type=bert_model, lang="en", device=device, verbose=False)
    out = df.copy()
    out["bertscore_p"] = [round(float(x), 4) for x in P]
    out["bertscore_r"] = [round(float(x), 4) for x in R]
    out["bertscore_f1"] = [round(float(x), 4) for x in F1]

    if sim_model is not None and embed_model is None:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(sim_model, device=device)
        prefix = "passage: " if "e5" in sim_model.lower() else ""
        cand_vecs = st.encode([prefix + c for c in cands], normalize_embeddings=True, show_progress_bar=False)
        ref_vecs = st.encode([prefix + r for r in refs], normalize_embeddings=True, show_progress_bar=False)
        cos = np.sum(cand_vecs * ref_vecs, axis=1)
        out["cosine_sim"] = [round(float(x), 4) for x in cos]
    elif embed_model is not None:
        cand_vecs = np.asarray(embed_model.get_text_embedding_batch(cands), dtype=np.float32)
        ref_vecs = np.asarray(embed_model.get_text_embedding_batch(refs), dtype=np.float32)
        cand_vecs /= np.linalg.norm(cand_vecs, axis=1, keepdims=True) + 1e-12
        ref_vecs /= np.linalg.norm(ref_vecs, axis=1, keepdims=True) + 1e-12
        cos = np.sum(cand_vecs * ref_vecs, axis=1)
        out["cosine_sim"] = [round(float(x), 4) for x in cos]
    return out


# ---------------------------------------------------------------- Cat 04: RAGAS
class _LlamaIndexEmbeddingsAdapter:
    """Minimal LangChain-compatible wrapper around Denguide's BGE-M3 embed_model for RAGAS."""

    def __init__(self, embed_model):
        self.embed_model = embed_model

    def embed_documents(self, texts):
        return self.embed_model.get_text_embedding_batch(list(texts))

    def embed_query(self, text):
        return self.embed_model.get_text_embedding(text)


def _extract_contexts(row):
    raw = getattr(row, "used_contexts_json", None)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if str(x).strip()]
        except Exception:
            pass
    ctx = str(getattr(row, "context", "") or "").strip()
    return [c.strip() for c in ctx.split("\n\n") if c.strip()] if ctx else []


def compute_ragas_df(df, api_key, embed_model, judge_model=None):
    """Run RAGAS 5 metrics (Faithfulness, ResponseRelevancy, ContextPrecision, ContextRecall, FactualCorrectness)."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas import EvaluationDataset, SingleTurnSample, evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    model_name = judge_model or CONFIG["judge_model"]
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key, temperature=0))
    emb = LangchainEmbeddingsWrapper(_LlamaIndexEmbeddingsAdapter(embed_model))

    samples = []
    eval_indices = []
    for idx, row in df.iterrows():
        ctxs = _extract_contexts(row)
        # RAGAS context/faithfulness metrics require at least one retrieved context (in-scope answered rows)
        if not ctxs:
            continue
        samples.append(SingleTurnSample(
            user_input=str(row["question"]),
            response=strip_citations(row["answer"]),
            retrieved_contexts=ctxs,
            reference=str(row["reference_answer"] or ""),
        ))
        eval_indices.append(idx)

    out = df.copy()
    col_map = {
        "faithfulness": "ragas_faithfulness",
        "answer_relevancy": "ragas_response_relevancy",
        "llm_context_precision_with_reference": "ragas_context_precision",
        "context_recall": "ragas_context_recall",
        "factual_correctness": "ragas_factual_correctness",
    }
    for dest in col_map.values():
        out[dest] = np.nan

    if not samples:
        return out

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
        FactualCorrectness(),
    ]
    result = ragas_evaluate(
        dataset=EvaluationDataset(samples=samples),
        metrics=metrics,
        llm=llm,
        embeddings=emb,
        raise_exceptions=False,
    )
    res_df = result.to_pandas()
    for raw_col, dest_col in col_map.items():
        # Match exact or prefix (e.g., factual_correctness(mode=f1))
        matched = [c for c in res_df.columns if c == raw_col or c.startswith(raw_col)]
        if matched:
            vals = res_df[matched[0]].tolist()
            for row_idx, val in zip(eval_indices, vals):
                out.at[row_idx, dest_col] = round(float(val), 4) if pd.notna(val) else np.nan
    return out


# ---------------------------------------------------------------- Cat 05: LLM-as-a-Judge
def compute_llm_judge_df(df, api_key, judge_model=None, pause_s=1.0, max_retries=3):
    """Score all 50 queries on 5 rubric dimensions (1-5) using Gemini API structured JSON."""
    from google import genai
    from google.genai import types

    model_name = judge_model or CONFIG["judge_model"]
    client = genai.Client(api_key=api_key)
    dims = ["correctness", "completeness", "relevance", "coherence", "hallucination_free"]
    results = {f"judge_{d}": [] for d in dims}
    results["judge_rationale"] = []

    for row in df.itertuples():
        prompt = JUDGE_RUBRIC_PROMPT.format(
            question=row.question,
            in_scope=row.in_scope,
            reference_answer=row.reference_answer,
            context=(str(row.context or "")[:3000] or "(none - gated refusal)"),
            answer=row.answer,
        )
        parsed = None
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                parsed = json.loads(resp.text)
                break
            except Exception as exc:
                if attempt == max_retries - 1:
                    parsed = {d: np.nan for d in dims}
                    parsed["rationale"] = f"ERROR: {exc}"
                else:
                    time.sleep(pause_s * (attempt + 2))
        for d in dims:
            val = parsed.get(d, np.nan)
            results[f"judge_{d}"].append(float(val) if pd.notna(val) else np.nan)
        results["judge_rationale"].append(str(parsed.get("rationale", "")))
        if pause_s > 0:
            time.sleep(pause_s)

    out = df.copy()
    for k, v in results.items():
        out[k] = v
    return out


# ---------------------------------------------------------------- Cat 06: Efficiency + Master Summary
def compute_efficiency_summary(df):
    """Aggregate Category 06 computational efficiency metrics (over LLM-answered rows + overall latency)."""
    answered = df[~df["refused"].astype(bool)] if "refused" in df.columns else df
    def _mean(frame, col):
        if col not in frame.columns or frame[col].dropna().empty:
            return np.nan
        return round(float(frame[col].dropna().mean()), 3)
    return {
        "latency_s_mean": _mean(answered, "latency_s"),
        "latency_s_all_mean": _mean(df, "latency_s"),
        "gen_tok_per_s_mean": _mean(answered, "gen_tok_per_s"),
        "ttft_s_mean": _mean(answered, "ttft_s"),
        "input_tokens_mean": _mean(answered, "input_tokens"),
        "output_tokens_mean": _mean(answered, "output_tokens"),
        "total_tokens_mean": _mean(answered, "total_tokens"),
    }


def build_rubric_summary_table(model_dfs):
    """Build a unified side-by-side summary across all 6 rubric categories and targets."""
    rows = []
    for model_name, df in model_dfs.items():
        rm = retrieval_metrics(df) if "relevant_flags" in df.columns else {}
        k = len(df["relevant_flags"].iloc[0]) if "relevant_flags" in df.columns and len(df) else CONFIG["top_k"]
        eff = compute_efficiency_summary(df)
        row = {
            "model": model_name,
            "precision@K": rm.get(f"precision@{k}", np.nan),
            "recall@K": rm.get(f"recall@{k}", np.nan),
            "f1@K": rm.get(f"f1@{k}", np.nan),
            "mrr": rm.get("mrr", np.nan),
            "ndcg@K": rm.get(f"ndcg@{k}", np.nan),
        }
        for col in [
            "rouge1_f1", "rouge2_f1", "rougeL_f1",
            "bertscore_p", "bertscore_r", "bertscore_f1", "cosine_sim",
            "ragas_faithfulness", "ragas_response_relevancy",
            "ragas_context_precision", "ragas_context_recall", "ragas_factual_correctness",
            "judge_correctness", "judge_completeness", "judge_relevance",
            "judge_coherence", "judge_hallucination_free",
        ]:
            if col in df.columns:
                sub = df.loc[df["in_scope"] == 1, col].dropna() if (col in ("ragas_context_precision", "ragas_context_recall") and "in_scope" in df.columns) else df[col].dropna()
                row[col] = round(float(sub.mean()), 3) if not sub.empty else np.nan
            else:
                row[col] = np.nan
        row.update(eff)
        rows.append(row)
    return pd.DataFrame(rows)
