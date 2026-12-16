"""
Cat 03 semantic scores, the same calls as src/metrics_rubric.compute_semantic_df (Run 16):
BERTScore with xlm-roberta-base (lang en, default layer, no baseline rescale) and cosine
similarity of multilingual-e5-base embeddings with the "passage: " prefix. Citations stripped.
Needs PyTorch, bert-score and sentence-transformers. No other repo imports, so it can run in its own venv.
Usage: python cat03_semantic.py OUT/tables/per_query_answers.csv OUT/tables/cat03_semantic.csv
"""
import re, sys
import numpy as np, pandas as pd
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
from bert_score import score as bert_score_fn
from sentence_transformers import SentenceTransformer

CITE_RE = re.compile(r"\(CPG\s+p\.?\s*[^)]+\)", re.IGNORECASE)    # same pattern as metrics_rubric


def strip_citations(text):
    return re.sub(r"\s+", " ", CITE_RE.sub("", str(text or ""))).strip()


path = sys.argv[1]
df = pd.read_csv(path)
refs = [str(x or "").strip() for x in df["reference_answer"]]
cands = [strip_citations(x) for x in df["answer"]]
P, R, F1 = bert_score_fn(cands, refs, model_type="xlm-roberta-base", lang="en", device="cpu", verbose=False)
df["bertscore_p"] = [round(float(x), 4) for x in P]
df["bertscore_r"] = [round(float(x), 4) for x in R]
df["bertscore_f1"] = [round(float(x), 4) for x in F1]
st = SentenceTransformer("intfloat/multilingual-e5-base", device="cpu")
cv = st.encode(["passage: " + c for c in cands], normalize_embeddings=True, show_progress_bar=False)
rv = st.encode(["passage: " + r for r in refs], normalize_embeddings=True, show_progress_bar=False)
df["cosine_sim"] = [round(float(x), 4) for x in np.sum(cv * rv, axis=1)]
df[["id", "system", "set", "search", "bertscore_p", "bertscore_r", "bertscore_f1", "cosine_sim"]].to_csv(sys.argv[2], index=False)
print(df.groupby(["system", "set", "search"])[["bertscore_p", "bertscore_r", "bertscore_f1", "cosine_sim"]].mean().round(3))
