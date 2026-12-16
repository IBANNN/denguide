"""
Denguide configuration.

Two folders:
    REPO_DIR  the GitHub repo (code, guideline PDF, development questions)
    WORK_DIR  outputs and private files (chunks, Chroma database, results, logs, unseen questions)
              Set with the DENGUIDE_DIR environment variable. On Colab the notebook points it to
              Google Drive. Locally it defaults to REPO_DIR/workspace (ignored by git).

Tuned values (for example the similarity cutoff) are saved to WORK_DIR/settings_override.json
and loaded automatically, so the notebook and the app always use the same settings.
"""
import json
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
REPO_DIR = Path(__file__).resolve().parents[1]
WORK_DIR = Path(os.environ.get("DENGUIDE_DIR", REPO_DIR / "workspace"))
BASE_DIR = WORK_DIR   # kept for older notebook cells

PDF_PATH = REPO_DIR / "data" / "raw" / "CPG Dengue 2023.pdf"
DEV_QUESTIONS = REPO_DIR / "eval" / "dev" / "dev_questions.csv"

PROCESSED_DIR = WORK_DIR / "data" / "processed"
PARAGRAPHS_PATH = PROCESSED_DIR / "paragraphs.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
CHROMA_DIR = WORK_DIR / "chroma_db"
UNSEEN_QUESTIONS = WORK_DIR / "eval" / "unseen" / "unseen_questions.csv"   # private, never in git before the final run
RESULTS_DIR = WORK_DIR / "results"
LOGS_DIR = WORK_DIR / "logs"
CONFIG_PATH = RESULTS_DIR / "config.json"
OVERRIDE_PATH = WORK_DIR / "settings_override.json"


# ---------------------------------------------------------------- source register
SOURCE_REGISTER = {
    "doh_cpg_2023": {
        "source_id": "doh_cpg_2023",
        "source_doc": "DOH CPG 2023",
        "citation_tag": "CPG",
        "title": "Philippine Clinical Practice Guideline on Dengue (May 2023)",
        "issuer": "Department of Health (DOH), Republic of the Philippines",
        "jurisdiction": "Philippines",
        "version": "May 2023",
        "source_role": "primary",
    },
    "india_ncvbdc_2023": {
        "source_id": "india_ncvbdc_2023",
        "source_doc": "India NCVBDC 2023",
        "citation_tag": "India NCVBDC 2023",
        "title": "National Guidelines for Clinical Management of Dengue Fever (2023)",
        "issuer": "National Center for Vector Borne Diseases Control (NCVBDC), India",
        "jurisdiction": "India (Supporting Reference)",
        "version": "2023",
        "source_role": "supporting",
    },
}

SOURCE_BY_DOC = {v["source_doc"]: v for v in SOURCE_REGISTER.values()}


def resolve_source_meta(source_doc="DOH CPG 2023"):
    """Return canonical source provenance metadata from SOURCE_REGISTER."""
    return dict(SOURCE_BY_DOC.get(source_doc, SOURCE_REGISTER["doh_cpg_2023"]))

# ---------------------------------------------------------------- settings
CONFIG = {
    # Knowledge base
    # PDF page numbers to keep (1-based). Page 2 = disclaimer and intended users.
    # Pages 12-124 = printed pages 1-113 (main body). Front matter lists and
    # appendices (pp. 125-211) are excluded.
    "keep_pdf_pages": [2] + list(range(12, 125)),

    # Chunking (word counts; 1 word is about 1.3 BGE-M3 tokens)
    "chunk_words": 350,      # about 450 tokens
    "overlap_words": 50,     # about 65 tokens carried into the next chunk
    "min_chunk_words": 12,   # drop tiny fragments
    # Sections left out of the index. "Key Clinical Issues and Questions" restates every
    # guideline question without answering it, so it outranked the real answers in testing.
    "exclude_sections": ["Key Clinical Issues and Questions"],

    # Embeddings and vector store
    "embed_model": "BAAI/bge-m3",
    "embed_max_length": 1024,
    "collection": "denguide",
    "collection_2docs": "denguide_2docs_v1",
    "chunks_2docs_path": str(REPO_DIR / "runs" / "Exp_2Docs_DOH_NCVBDC" / "chunks_2docs.jsonl"),
    "source_policy": "supporting_labeled",  # "supporting_labeled" or "primary_required"

    # Retrieval & two-stage cross-encoder reranking (DOH CPG 2023 only)
    "use_reranker": True,
    "reranker_model": "BAAI/bge-reranker-v2-m3",
    "reranker_max_length": 512,
    "candidate_k": 10,          # Stage 1 BGE-M3 candidates before reranking
    "top_k": 2,                 # Stage 2 max chunks (Adaptive K in [1, 2])
    "reranker_cutoff": 0.35,    # Dev-validated cross-encoder gate (Dev max OOS=0.2787)
    "adaptive_k": True,         # Keep Rank 2..top_k only if score >= secondary_reranker_cutoff
    "secondary_reranker_cutoff": 0.95,
    "sim_cutoff": 0.61,         # Dense-only cosine fallback cutoff when use_reranker=False

    # App query understanding (cloud app): rewrite messy questions before search, then let the
    # answer model decide from a few pieces instead of refusing on one search score.
    "query_rewrite": True,
    "app_context_k": 4,         # DOH pieces sent to the answer model in the app
    "app_supporting_k": 2,      # India pieces, used alone only when the DOH pieces do not answer
    "supporting_candidates": 4, # India candidates sent to the reranker in the cloud app
    "rewrite_skip_score": None, # cloud app: None = restate every question before the search;
                                # a number = restate only when the best DOH reranker score is below it
    # Cloud app reranker: the same bge-reranker-v2-m3, int8 ONNX (571 MB), runs on CPU without PyTorch
    "cloud_reranker_repo": "onnx-community/bge-reranker-v2-m3-ONNX",
    "cloud_reranker_file": "onnx/model_int8.onnx",
    "keyword_floor": 0.45,      # keyword-only (BM25) floor: blocks unrelated text only (dev OOS min 0.454)

    # Generators (Hugging Face IDs)
    "llms": {
        "Qwen3-8B": "Qwen/Qwen3-8B",
        "Gemma 4 26B-A4B": "google/gemma-4-26B-A4B-it",
        "Llama 3.3 70B": "meta-llama/Llama-3.3-70B-Instruct",
        # Archived supplementary models (preserved in runs/Run13* and runs/Run14*):
        # "Gemma 4 31B": "google/gemma-4-31B-it",
        # "Command-R 32B": "CohereLabs/c4ai-command-r-08-2024",
    },
    # Number format for 4-bit compute. "auto" = bfloat16 on Ampere+ (L4, A100, G4), float16 on T4.
    "compute_dtype": {
        "Qwen3-8B": "auto",
        "Gemma 4 26B-A4B": "bf16_or_fp32",
        "Llama 3.3 70B": "auto",
    },
    "max_new_tokens": 512,
    "do_sample": False,          # greedy decoding = same answer every run

    # App limits
    "max_query_chars": 500,

    # Independent LLM judge for RAGAS (Cat 04) & LLM-as-a-Judge (Cat 05)
    "judge_model": "microsoft/Phi-4",  # independent 4th-vendor judge (Cat 04-05)

    "seed": 42,
}


def ensure_dirs():
    """Create every output folder if it does not exist yet."""
    for d in [PROCESSED_DIR, CHROMA_DIR, UNSEEN_QUESTIONS.parent, RESULTS_DIR, LOGS_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def save_config(path=CONFIG_PATH):
    """Freeze the current settings to results/config.json (used before the unseen run)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(CONFIG, indent=2))
    return path


def load_frozen_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())


def save_override(**values):
    """Store tuned settings (e.g. sim_cutoff=0.61) in WORK_DIR so the app picks them up."""
    current = json.loads(OVERRIDE_PATH.read_text()) if OVERRIDE_PATH.exists() else {}
    current.update(values)
    OVERRIDE_PATH.parent.mkdir(parents=True, exist_ok=True)
    OVERRIDE_PATH.write_text(json.dumps(current, indent=2))
    CONFIG.update(values)
    return current


# Apply saved overrides on import.
if OVERRIDE_PATH.exists():
    CONFIG.update(json.loads(OVERRIDE_PATH.read_text()))
