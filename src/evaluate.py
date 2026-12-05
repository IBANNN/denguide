"""
Evaluation on the development and unseen question sets.

Question CSV columns
    id, question, type, reference_answer, gold_pages, in_scope
    gold_pages: printed CPG page numbers separated by ";" (empty for out-of-scope questions)
    in_scope:   1 if the guideline answers it, 0 if not

Metrics
    Retrieval precision@k, recall@k (hit rate), MRR   - from gold_pages, before the cutoff
    Refusal accuracy                                  - out-of-scope refused, in-scope answered
    Citation accuracy                                 - cited pages that were among the excerpts given
    Faithfulness                                      - optional Gemini judge on answered questions
    Latency                                           - seconds per question
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONFIG
from .rag import PROMPT_VERSION


# ---------------------------------------------------------------- question files
def load_questions(path):
    df = pd.read_csv(path, dtype={"gold_pages": str, "id": str}).fillna({"gold_pages": "", "reference_answer": ""})
    df["in_scope"] = df["in_scope"].astype(int)
    return df


def file_sha256(path):
    """Fingerprint of the unseen question file. Record it when the file is created."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _gold(pages_str):
    return {p.strip() for p in str(pages_str).split(";") if p.strip()}


def _hit_pages(hit):
    return {p.strip() for p in hit["pages"].split(",") if p.strip()}


CITATION = re.compile(r"CPG p\.\s*([0-9ivx,;\s\-–]+(?:and\s+[0-9ivx]+)?)")


def cited_pages(answer):
    """Page numbers cited in an answer, e.g. "(CPG p. 26, 27)" or "(CPG p. 104-105)" -> {"26", "27", ...}."""
    pages = set()
    for m in CITATION.finditer(str(answer)):
        for part in re.split(r"[,;\s]+|and", m.group(1)):
            part = part.strip()
            if re.fullmatch(r"\d+[-–]\d+", part):
                start, end = map(int, re.split(r"[-–]", part))
                pages |= {str(p) for p in range(start, end + 1)}
            elif re.fullmatch(r"\d+|[ivx]+", part):
                pages.add(part)
    return pages


def _sorted_pages(pages):
    return ";".join(sorted(pages, key=lambda p: (len(p), p)))


# ---------------------------------------------------------------- retrieval only
def retrieval_table(rag, questions):
    """Retrieve for every question (no LLM). Used for metrics and cutoff tuning."""
    rows = []
    for q in questions.itertuples():
        hits = rag.retrieve(q.question)
        gold = _gold(q.gold_pages)
        relevant = [bool(gold & _hit_pages(h)) for h in hits]
        rows.append({
            "id": q.id, "type": q.type, "in_scope": q.in_scope,
            "top_score": hits[0]["score"] if hits else -1.0,
            "retrieved_pages": " | ".join(h["pages"] for h in hits),
            "scores": " | ".join(f"{h['score']:.3f}" for h in hits),
            "relevant_flags": relevant,
        })
    return pd.DataFrame(rows)


def _ndcg(flags):
    """Binary nDCG@k over a list of boolean relevance flags."""
    n_rel = sum(bool(x) for x in flags)
    if n_rel == 0:
        return 0.0
    dcg = sum(1.0 / np.log2(i + 2) for i, x in enumerate(flags) if x)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(n_rel))
    return float(dcg / idcg)


def retrieval_metrics(table, fixed_k=None):
    """
    Retrieval metrics over in-scope questions.
    Separates fixed-K evaluation from variable-length Adaptive-K evaluation (never infers fixed K
    from Row 1 of a variable-length list) and reports Hit Rate alongside conventional Recall.
    """
    t = table[table["in_scope"] == 1]
    if t.empty:
        return {}
    flags_series = t["relevant_flags"].apply(lambda f: list(f[:fixed_k]) if fixed_k else list(f))
    lengths = flags_series.apply(len)
    is_fixed = (fixed_k is not None) or (lengths.nunique() == 1)
    k_lbl = str(fixed_k if fixed_k is not None else int(lengths.iloc[0])) if is_fixed else "adaptive"

    precision = flags_series.apply(lambda f: (sum(f) / (fixed_k or len(f))) if (fixed_k or len(f)) else 0.0)
    hit_rate = flags_series.apply(lambda f: 1.0 if any(f) else 0.0)
    f1 = (2 * precision * hit_rate / (precision + hit_rate)).fillna(0.0)
    mrr = flags_series.apply(lambda f: next((1 / (i + 1) for i, x in enumerate(f) if x), 0.0))
    ndcg = flags_series.apply(_ndcg)

    out = {
        f"precision@{k_lbl}": round(float(precision.mean()), 3),
        f"recall@{k_lbl}": round(float(hit_rate.mean()), 3),
        f"hit_rate@{k_lbl}": round(float(hit_rate.mean()), 3),
        f"f1@{k_lbl}": round(float(f1.mean()), 3),
        "mrr": round(float(mrr.mean()), 3),
        f"ndcg@{k_lbl}": round(float(ndcg.mean()), 3),
        "avg_k": round(float(lengths.mean()), 2),
        "n_in_scope": int(len(t)),
    }
    if not is_fixed:
        out["k_distribution"] = {int(k): int(v) for k, v in lengths.value_counts().sort_index().items()}
    return out


_SRC_CITE_RE = re.compile(
    r"\((?P<src>DOH\s+CPG\s+2023|CPG|India\s+NCVBDC\s+2023)[,\s]+p\.?\s*(?P<pages>[ivxlcdm0-9,\s\-–]+)\)",
    re.I,
)


def cited_sources_and_pages(answer):
    """Extract (source_id, page) pairs from source-aware citations in an answer."""
    pairs = set()
    for m in _SRC_CITE_RE.finditer(answer or ""):
        raw_src = m.group("src").strip().lower()
        src_id = "india_ncvbdc_2023" if "ncvbdc" in raw_src else "doh_cpg_2023"
        for tok in re.split(r"[,\s\-–]+", m.group("pages").strip()):
            tok = tok.strip().lower()
            if tok and re.fullmatch(r"[ivxlcdm]+|\d+", tok):
                pairs.add((src_id, tok))
    return pairs


def validate_source_citations(answer, used_hits, refused=False):
    """
    Validate that every cited (source_id, page) pair belongs to the exact matching source
    in used_hits (prevents citing India NCVBDC passages as DOH CPG).
    """
    if refused:
        return {
            "source_citation_valid": True,
            "wrong_source_citations": [],
            "unsupported_page_citations": [],
            "missing_citation": False,
        }
    cited = cited_sources_and_pages(answer)
    given_by_src = {}
    all_given_pages = set()
    for h in used_hits or []:
        sid = h.get("source_id") or ("india_ncvbdc_2023" if "ncvbdc" in str(h.get("source_doc", "")).lower() else "doh_cpg_2023")
        pages = {p.strip().lower() for p in str(h.get("pages", "")).split(",") if p.strip()}
        given_by_src.setdefault(sid, set()).update(pages)
        all_given_pages.update(pages)

    wrong_source = []
    unsupported_page = []
    for sid, pg in sorted(cited):
        if pg in given_by_src.get(sid, set()):
            continue
        elif pg in all_given_pages:
            wrong_source.append(f"{sid}:p.{pg}")
        else:
            unsupported_page.append(f"{sid}:p.{pg}")

    missing = len(cited) == 0
    return {
        "source_citation_valid": (not wrong_source) and (not unsupported_page) and (not missing),
        "wrong_source_citations": wrong_source,
        "unsupported_page_citations": unsupported_page,
        "missing_citation": missing,
    }


def tune_cutoff(table, grid=None):
    """
    Pick the similarity cutoff that best separates in-scope from out-of-scope questions
    using the top retrieval score. Run on the DEV set only.
    When several cutoffs tie, take the middle one, so the margin is about equal on both sides.
    """
    grid = grid if grid is not None else np.round(np.arange(0.30, 0.80, 0.01), 2)
    rows = []
    for c in grid:
        answered = table["top_score"] >= c
        correct = np.where(table["in_scope"] == 1, answered, ~answered)
        rows.append({"cutoff": c, "refusal_accuracy": correct.mean(),
                     "in_scope_kept": answered[table["in_scope"] == 1].mean(),
                     "out_scope_refused": (~answered)[table["in_scope"] == 0].mean()})
    curve = pd.DataFrame(rows)
    tied = curve[curve["refusal_accuracy"] == curve["refusal_accuracy"].max()]
    tied = tied[tied["in_scope_kept"] == tied["in_scope_kept"].max()]
    best = tied["cutoff"].iloc[len(tied) // 2]      # middle of the tied range
    return float(best), curve


# ---------------------------------------------------------------- full runs
def run_questions(rag, questions, model_name, out_csv=None):
    """Answer every question with the current LLM and save one row per question."""
    rows = []
    for q in questions.itertuples():
        res = rag.answer(q.question)
        gold = _gold(q.gold_pages)
        rows.append({
            "id": q.id, "model": model_name, "type": q.type, "in_scope": q.in_scope,
            "question": q.question, "reference_answer": q.reference_answer,
            "answer": res["answer"], "refused": res["refused"], "error": res["error"],
            "latency_s": res["latency_s"],
            "ttft_s": res.get("ttft_s"),
            "gen_tok_per_s": res.get("gen_tok_per_s"),
            "input_tokens": res.get("input_tokens", 0),
            "output_tokens": res.get("output_tokens", 0),
            "total_tokens": res.get("total_tokens", 0),
            "top_score": res["retrieved"][0]["score"] if res["retrieved"] else -1.0,
            "retrieved_chunk_ids": " | ".join(h["chunk_id"] for h in res["retrieved"]),
            "retrieved_pages": " | ".join(h["pages"] for h in res["retrieved"]),
            "used_pages": " | ".join(h["pages"] for h in res["used"]),
            "relevant_flags": [bool(gold & _hit_pages(h)) for h in res["retrieved"]],
            "context": "\n\n".join(f"[p. {h['pages']}] {h['text']}" for h in res["used"]),
            "used_contexts_json": json.dumps([h["text"] for h in res["used"]], ensure_ascii=False),
            "prompt_version": PROMPT_VERSION,
        })
        # Citation check: every cited page should be one of the pages the LLM was given.
        given = set().union(*[_hit_pages(h) for h in res["used"]])
        cited = set() if res["refused"] else cited_pages(res["answer"])
        rows[-1].update(pages_given=_sorted_pages(given), pages_cited=_sorted_pages(cited),
                        cited_not_given=_sorted_pages(cited - given))
        print(f"{q.id:>6} | {res['latency_s']:>5}s | refused={res['refused']} | {res['answer'][:70]!r}")
    df = pd.DataFrame(rows)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


def refusal_metrics(df):
    answered = ~df["refused"]
    correct = np.where(df["in_scope"] == 1, answered, ~answered)
    out = df[df["in_scope"] == 0]
    ins = df[df["in_scope"] == 1]
    return {"refusal_accuracy": round(correct.mean(), 3),
            "out_of_scope_refused": round(out["refused"].mean(), 3) if len(out) else None,
            "in_scope_wrongly_refused": round(ins["refused"].mean(), 3) if len(ins) else None}


def citation_metrics(df):
    """Citation accuracy over answered questions: cited pages that were among the excerpts given."""
    if "pages_cited" not in df:
        return {}
    answered = df[~df["refused"] & df["error"].isna()]
    split = lambda s: [p for p in str(s).split(";") if p and p != "nan"]
    n_cited = answered["pages_cited"].apply(lambda s: len(split(s)))
    n_outside = answered["cited_not_given"].apply(lambda s: len(split(s)))
    total = int(n_cited.sum())
    return {"citation_accuracy": round(1 - n_outside.sum() / total, 3) if total else None,
            "answers_without_citation": int((n_cited == 0).sum())}


def latency_metrics(df):
    lat = df.loc[df["error"].isna(), "latency_s"]
    return {"latency_mean_s": round(lat.mean(), 2), "latency_median_s": round(lat.median(), 2)}


# ---------------------------------------------------------------- optional LLM judge
JUDGE_PROMPT = """You check whether an answer is supported by the given context from a clinical guideline.

Context:
{context}

Answer:
{answer}

Split the answer into separate factual claims (ignore page citations).
For each claim decide if the context directly supports it.
Return JSON only, in this form:
{{"claims": [{{"claim": "...", "supported": true}}], "notes": "short reason for any unsupported claim"}}"""


def judge_faithfulness(df, api_key, model=None, pause_s=4.0, max_retries=3):
    """
    Score faithfulness = supported claims / total claims for each answered question.
    Uses the Gemini API (free tier is rate limited, so the loop pauses between calls).
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    model = model or CONFIG["judge_model"]
    scores, notes = [], []
    for row in df.itertuples():
        if row.refused or row.error or not row.context:
            scores.append(np.nan); notes.append("refused or no context"); continue
        prompt = JUDGE_PROMPT.format(context=row.context, answer=row.answer)
        for attempt in range(max_retries):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json"))
                data = json.loads(resp.text)
                claims = data.get("claims", [])
                supported = sum(bool(c.get("supported")) for c in claims)
                scores.append(supported / len(claims) if claims else np.nan)
                notes.append(data.get("notes", ""))
                break
            except Exception as e:                       # rate limit or bad JSON: wait and retry
                if attempt == max_retries - 1:
                    scores.append(np.nan); notes.append(f"judge error: {e}")
                time.sleep(pause_s * (attempt + 2))
        time.sleep(pause_s)
    out = df.copy()
    out["faithfulness"] = scores
    out["judge_notes"] = notes
    return out


# ---------------------------------------------------------------- summary
def summarize(run_dfs):
    """One row per model with every metric. run_dfs: dict model_name -> results DataFrame."""
    rows = []
    for name, df in run_dfs.items():
        row = {"model": name}
        row.update(retrieval_metrics(df))
        row.update(refusal_metrics(df))
        row.update(citation_metrics(df))
        if "faithfulness" in df:
            row["faithfulness_mean"] = round(df["faithfulness"].mean(), 3)
        if "correctness" in df:
            row["correctness_mean_1to5"] = round(df["correctness"].mean(), 2)
        row.update(latency_metrics(df))
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- saved results and manual ratings
def load_results(path):
    """Reload a saved run. relevant_flags is stored as text in the CSV, so parse it back."""
    import ast
    df = pd.read_csv(path, dtype={"id": str})
    df["relevant_flags"] = df["relevant_flags"].apply(ast.literal_eval)
    df["error"] = df["error"].where(df["error"].notna(), None)
    return df


def export_rating_sheet(run_dfs, path, overwrite=False):
    """
    One sheet for two raters to score correctness (1 = wrong, 5 = fully correct) without seeing the model name.
    Each answer gets a row code (R001, R002, ...). The key file links row codes to models,
    so raters may sort or filter the sheet. An existing sheet is kept unless overwrite=True,
    since it may already hold ratings.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists and may hold ratings. "
                              "Use overwrite=True only to start the ratings again.")
    rows = []
    for name, df in run_dfs.items():
        part = df[["id", "question", "reference_answer", "answer"]].copy()
        part["model"] = name
        rows.append(part)
    sheet = pd.concat(rows).sample(frac=1, random_state=CONFIG["seed"]).reset_index(drop=True)
    sheet.insert(0, "row", [f"R{i:03d}" for i in range(1, len(sheet) + 1)])
    sheet["rater1_1to5"] = ""
    sheet["rater2_1to5"] = ""
    sheet.drop(columns="model").to_csv(path, index=False)          # blind copy for raters
    sheet[["row", "id", "model"]].to_csv(path.with_name(path.stem + "_key.csv"), index=False)
    return sheet


def attach_ratings(df, model_name, rated_path):
    """Average the two raters' scores and add a 'correctness' column to one model's results."""
    rated_path = Path(rated_path)
    rated = pd.read_csv(rated_path, dtype={"id": str, "row": str})
    key = pd.read_csv(rated_path.with_name(rated_path.stem + "_key.csv"), dtype={"id": str, "row": str})
    rated = rated.merge(key[["row", "model"]], on="row", how="left")   # match by row code, not row order
    rated = rated[rated["model"] == model_name].copy()
    rated["correctness"] = rated[["rater1_1to5", "rater2_1to5"]].astype(float).mean(axis=1)
    # Drop an older correctness column so the cell can be run again safely.
    return df.drop(columns="correctness", errors="ignore").merge(rated[["id", "correctness"]], on="id", how="left")
