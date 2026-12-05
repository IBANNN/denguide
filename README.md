# Denguide

A retrieval-augmented (RAG) chatbot for DOH Dengue Guideline lookup in primary care.
AI3 Machine Project, Group 11: Aldea, Adrian Ivan D. · Balugay, Ricci Marcelino P. · Dorosan, Jessica Danielle D.

Denguide answers clinician questions using only the DOH Clinical Practice Guideline on Dengue (May 2023).
Each answer cites the guideline page. Questions the guideline does not cover get a fixed refusal.
The project compares two open-weight LLMs inside the same pipeline: **Qwen3-8B** and **Gemma 3 12B-IT**.

## Repository layout

```
denguide/
├── app.py                     Streamlit chat app
├── src/
│   ├── config.py              paths and every setting (chunk size, top-k, cutoff, model IDs)
│   ├── ingest.py              PDF -> clean paragraphs -> chunks
│   ├── index.py               BGE-M3 embeddings + Chroma vector store
│   ├── llm.py                 Qwen3-8B / Gemma 3 12B in 4-bit (needs a GPU)
│   ├── rag.py                 retrieval, cutoff, grounded prompt, refusal
│   └── evaluate.py            metrics, cutoff tuning, judge, blind ratings
├── notebooks/
│   └── Denguide_RAG_Group11.ipynb   Colab notebook (Sections 0-10 of the spec), latest run
├── eval/
│   ├── dev/dev_questions.csv  40 development questions (tuning only; d16-d40 added for Run 05)
│   └── unseen/                template only; the real unseen set stays private (see below)
├── data/raw/                  CPG Dengue 2023.pdf
├── tests/                     CPU tests with stand-in models
├── docs/                      progress report, model rationale, progress deck
├── outputs/                   copy of the Drive work folder, pushed from Colab (latest chunks, index, results, logs)
└── runs/                      every Colab run, numbered: run index, settings, issue tracker (runs/README.md)
    └── RunNN_<date>_<step>_<name>/   notebook and result files of that run
```

Generated files (chunks, Chroma database, results, logs) go to the **work folder**: Google Drive on Colab,
or `workspace/` locally. Set it with the `DENGUIDE_DIR` environment variable. At the end of each Colab session,
`save_to_github()` in the notebook copies the Drive folder to `outputs/` in this repo and pushes it.
The unseen question set stays out of `outputs/` until the final run.

## How we work

| Where | What |
|---|---|
| **Claude Code / VS Code (laptop)** | Edit code, run `python -m pytest -q`, commit and push |
| **GitHub** | Single source of truth; issues, milestones and pull requests |
| **Google Colab (T4 GPU)** | Pull the latest code, build the index, run the LLMs, save results to Drive, push them to `outputs/` |

Branch per task (`step1-index`, `step2-qwen-dev`, ...), open a pull request, and have one other member review it.

## Running on Colab


1. Runtime > Change runtime type > **T4 GPU**.
2. Colab Secrets: `HF_TOKEN` (Hugging Face read token), `GITHUB_TOKEN` (fine-grained token for this repo with Contents: Read and write), optional `GEMINI_API_KEY` (judge).
3. Accept the Gemma license at https://huggingface.co/google/gemma-3-12b-it with the same Hugging Face account.
4. Open `notebooks/Denguide_RAG_Group11.ipynb` in Colab (File > Open notebook > GitHub) and run from the top.
5. End of session: set `GITHUB_USER` in Section 0.2 to your username and run the last cell (`save_to_github`).
   Save the notebook with File > Save a copy in GitHub.

## Running locally (CPU, no LLM)

```bash
uv sync                                  # Python 3.12 environment from pyproject.toml + uv.lock
uv run pytest -q                         # CPU tests with stand-in models (10 tests)
uv run python -c "from src.ingest import run_ingest; print(run_ingest()[2])"   # cleaning + chunking
```
*(Or with pip: `pip install -r requirements.txt && python -m pytest -q`.)*
The LLMs and BGE-M3 need a GPU for reasonable speed, so model runs happen on Colab.

## Unseen test set (leakage control)

- 50 questions: one member wrote 40 **before any tuning**; 10 more (U41-U50) were added on 2026-11-26 to reach the course minimum of 50 (see `runs/README.md`).
- The file lived only in the private Drive work folder (`eval/unseen/unseen_questions.csv`) throughout development.
- Its SHA-256 hash (`bef34b6a803391c44c0bee5222316cbef933379ea17a0fca3ea7a70252bbd55e`) was verified before the final run (`FINAL_RUN_DONE = True`).

## Status

- [x] Topic, users, knowledge base, model selection (see `docs/`)
- [x] Cleaning and chunking (114 of 211 pages kept, 53 tables rebuilt, 151 chunks)
- [x] Code for indexing, RAG, evaluation and app (tested with stand-ins, Python 3.12 + `uv`)
- [x] Step 1: unseen set written and hashed; Colab setup; BGE-M3 index; cutoff tuned on dev set (`0.61`, Run 01)
- [x] Step 2: dev runs of Qwen3-8B and Gemma 3 12B, prompt optimization (`v2` → `v3`), and Top-K / threshold / ranking experiments (Runs 02–07, `Exp_Phase3–5`)
- [x] Step 3: frozen configuration (`outputs/results/config.json`) and final 50-question unseen evaluation for both models (Run 08; `Recall@4 0.930`, `nDCG@4 0.754`, `OOS refused 1.000`, `Citation 0.983`)
- [x] Step 4: two-stage reranking (`BAAI/bge-reranker-v2-m3`, Adaptive `K in [1, 2]`), bilingual retrieval normalization, Prompt `v3.4`, corpus ablations (`Run 09`–`Run 13`), and final **3-vendor unrelated evaluation (`Run 14`: Qwen3-8B, Gemma 4 26B-A4B, Llama 3.3 70B; independent Phi-4 + E5-base scoring) passing all 19/19 rubric targets** (`P@K 0.651`, `R@K 0.860`, `F1@K 0.721`, `MRR 0.791`, `Citation 1.000`, `Refusal 0.980–1.000`)
- [ ] Step 5: IEEE paper, notebook write-up, deck, video
- [ ] Step 6: submit and demo

## AI use

Parts of this code, documentation, and evaluation analysis were assisted by Claude (Anthropic) and Google Gemini. The group authors, runs, validates, and explains every part of the submission, and declares all AI assistance with transcripts in the References section as required by the course.