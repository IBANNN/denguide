# Run 22: Run 18 on a CPU host + Groq answer check

**Status (2026-12-17): code ready, answer check not run yet** (waiting for Colab GPU quota).

## What's in this branch
- `src/groq_llm.py`: Groq chat client (from deploy/streamlit-cloud) so the Run 18 app can answer without a GPU.
- `app.py`: uses Groq automatically when there is no GPU and `GROQ_API_KEY` is set; reranker on by default then.
- `deploy/hf_space/` + `scripts/build_hf_space.sh`: Docker Space for the Run 18 app on a free CPU Hugging Face Space.
- `deploy/prebuilt_index/chroma_db`: the 187-chunk index built from the precomputed BGE-M3 vectors (no re-embedding).
- `scripts/run22_groq_answer_check.py`: live vs run16 vs run18 answers via Groq (Llama 3.3 70B) on stress_v1_1,
  stress_v2, stress_v3_taglish; reports refusal of out-of-scope questions (gate vs LLM) and answer rate.

## Running the check (Colab, T4)
Secret `GROQ_API_KEY` with notebook access, then:
```
import os; from google.colab import userdata; os.environ['GROQ_API_KEY'] = userdata.get('GROQ_API_KEY')
!git clone -q --depth 1 -b run22 https://github.com/IBANNN/denguide /content/r22
!pip -q install "llama-index-core>=0.14.26,<0.15" "llama-index-vector-stores-chroma>=0.7.0,<0.8" "llama-index-embeddings-huggingface>=0.9.0,<0.10" "chromadb>=1.5.9,<2" sacremoses
# cloud files for the 'live' config
!R=https://raw.githubusercontent.com/IBANNN/denguide/deploy/streamlit-cloud; C=/content/cloud; mkdir -p $C/data/processed $C/runs/Exp_2Docs_DOH_NCVBDC && wget -q $R/data/processed/chunks_2docs_bge_m3.npz -O $C/data/processed/chunks_2docs_bge_m3.npz && wget -q $R/runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl -O $C/runs/Exp_2Docs_DOH_NCVBDC/chunks_2docs.jsonl
!cd /content/r22 && DENGUIDE_DIR=/content/r22/deploy/prebuilt_index python -u scripts/run22_groq_answer_check.py --cloud-dir /content/cloud
```
On a CPU-only runtime the search step took ~2.5 min per question (142 questions = ~6 h), so it was stopped.
Groq's free tier has a daily token cap; the script saves answers and resumes.
