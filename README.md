# Denguide

**AI3 Machine Project — Group 11**  
Aldea, Adrian Ivan D. · Balugay, Ricci Marcelino P. · Dorosan, Jessica Danielle D.

Denguide is a retrieval-augmented generation (RAG) clinical lookup assistant for Filipino primary care providers. It answers dengue diagnosis, management, and prevention questions strictly from curated 2023 clinical guidelines, enforces source-accurate inline citations, supports both English and Filipino/Taglish queries, and refuses out-of-scope questions.

> **Prototype notice:** Denguide is a research prototype for health professionals and does not replace clinical judgment. Do not enter patient names or personal identifiers.

## Architecture at a Glance

- **Curated 2-Document Knowledge Base (`denguide_2docs_v1`, 187 chunks):**
  - **Primary (151 chunks):** Philippine Department of Health (DOH) *Clinical Practice Guideline on Dengue* (May 2023) (`src/ingest.py`).
  - **Supporting (36 chunks):** Curated 27 primary-care pages from the India NCVBDC *National Guidelines for Clinical Management of Dengue Fever* (2023) (`src/ingest_supporting.py`).
- **Two-Stage Retrieval & Source Policy (`src/rag.py`):**
  - Bilingual Filipino/Taglish retrieval-only query normalization (`FILIPINO_CLINICAL_GLOSSARY`).
  - Stage 1 dense retrieval with `BAAI/bge-m3` (`candidate_k = 10`, ChromaDB).
  - Stage 2 cross-encoder reranking with `BAAI/bge-reranker-v2-m3`, dev-calibrated refusal gate (`reranker_cutoff = 0.35`), and Adaptive `K in [1, 2]` (`secondary_reranker_cutoff = 0.95`).
  - Code-level `source_policy` enforcement (`supporting_labeled` or `primary_required`) and source-aware citations (`Prompt v3.5`: `(CPG p. X)` for DOH CPG; `(India NCVBDC 2023, p. X)` for supporting guidance).
- **Three Unrelated Open-Weight LLMs:**
  - `Qwen/Qwen3-8B` (Alibaba, 8B Dense)
  - `google/gemma-4-26B-A4B-it` (Google, 26B/4B-active MoE)
  - `meta-llama/Llama-3.3-70B-Instruct` (Meta, 70B Dense, 4-bit NF4)
- **Independent 4th-Vendor Evaluation (`src/metrics_rubric.py`):**
  - `microsoft/Phi-4` (14B, greedy decoding) for Cat 04–05 judging, `intfloat/multilingual-e5-base` for Cat 03 Cosine Similarity, `xlm-roberta-base` for BERTScore, `ROUGE-1/2/L`, and streaming Cat 06 efficiency telemetry.

## Repository Layout

- `src/config.py` — Shared settings, `SOURCE_REGISTER`, thresholds, and 3-vendor model config.
- `src/ingest.py` / `src/ingest_supporting.py` — PDF parsing and chunking for DOH CPG 2023 and India NCVBDC 2023.
- `src/index.py` — `BAAI/bge-m3` embeddings and persistent versioned ChromaDB collections (`denguide_2docs_v1`) with explicit stable chunk IDs.
- `src/rag.py` — `DenguideRAG`, `build_rag()` shared factory, bilingual normalization, reranker, source-policy enforcement, and `Prompt v3.5`.
- `src/llm.py` — Local 4-bit/bf16 Hugging Face LLM loader with streaming TTFT & throughput metrics.
- `src/evaluate.py` / `src/metrics_rubric.py` — Fixed-K vs. Adaptive-K retrieval metrics, `(source_id, page)` citation validator, ROUGE, BERTScore, E5 Cosine, RAGAS, and LLM-as-a-Judge helpers.
- `app.py` — Streamlit clinical lookup web app using `build_rag()`, provenance display, GPU-aware reranker toggle, and privacy-safe logging (no raw user queries persisted).
- `notebooks/` — Standalone reproducible notebooks (`Denguide_RAG_Group11_2Docs_Final.ipynb`, `Denguide_RAG_Group11_Final.ipynb`, and original `Denguide_RAG_Group11.ipynb`).
- `scripts/` — Subprocess-isolated Colab evaluation runners and 300-DPI IEEE paper figure generator (`generate_paper_figures.py`).
- `runs/` — Immutable archived evaluation runs (`Run01`–`Run15`), 300-DPI figures, and `runs/README.md`.
- `tests/test_pipeline.py` — 16 automated unit and regression tests.

## Running Locally (CPU — Retrieval-Only Demo & Tests)

```bash
uv sync
uv run pytest -v
uv run streamlit run app.py
```

In the Streamlit sidebar, select **`Retrieval only (no LLM)`** on CPU laptops to test the 187-chunk 2-Docs index, source provenance cards, bilingual search, reranker toggle, and refusal policy without needing a GPU.

## Running Full 3-Vendor Evaluation on Google Colab (G4 / A100 GPU)

1. Open `notebooks/Denguide_RAG_Group11_2Docs_Final.ipynb` on Google Colab (G4 96GB or A100-80GB runtime).
2. Add `HF_TOKEN` (with access to Gemma 4 and Llama 3.3) to Colab Secrets.
3. Run the notebook cells or invoke `PYTHONPATH=. python scripts/run_colab_run15_2docs_3vendor.py --stage all` (runs each model in an isolated subprocess with automatic Hugging Face cache cleanup).

## Evaluation Summary (All 19 / 19 AI3 Rubric Targets Passed)

| Configuration | Prec@K (`>=0.60`) | Rec@K (`>=0.80`) | F1@K (`>=0.65`) | MRR (`>=0.70`) | ROUGE-1 (`>=0.40`) | BERTScore F1 (`>=0.80`) | E5 Cosine (`>=0.75`) | Citation Acc (Uncited) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DOH-Only (`Run14`, 151 chunks)** | 0.651 | 0.860 | 0.721 | 0.791 | 0.488–0.519 | 0.892–0.895 | 0.896–0.899 | **1.000** (0 / 150) |
| **2-Docs (`Run15`, 187 chunks)** | 0.651 | 0.860 | 0.721 | **0.802** | 0.488–0.512 | 0.892–0.894 | 0.893–0.899 | **1.000** (0 / 150) |

See `runs/README.md` for full per-model breakdowns across all 6 rubric categories and archived supplementary models (`Gemma 4 31B`, `Command-R 32B`).

## AI Use

Parts of this code, documentation, and evaluation analysis were assisted by Claude (Anthropic) and Google Gemini. The group authors, runs, validates, and explains every part of the submission, and declares all AI assistance with transcripts in the References section as required by the course.
