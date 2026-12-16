# Run 21: cloud app query understanding (dev set)

Status: done for both dev sets (clean and messy, before and after). The unseen set is not used.

Branch `fix/query-understanding`, built on `deploy/streamlit-cloud` (`5789b1d`). Code state of this run: commit `0df18ca`.
Scripts: `scripts/run21_cloud_app/`. Notebook: `notebooks/Denguide_RAG_Group11_Run21_CloudAppQueryUnderstanding.ipynb`.
Runs 17 to 20 are on branches `run17` to `run20`. This run follows them. Run 22 builds on this run.

## How this relates to Runs 17 to 20

- Run 20 scored the live cloud app's retrieval on fresh held-out sets. It found weak generalization: hit rate 0.52 to 0.61 on fresh English-heavy sets and 0.25 on fresh Taglish. The right chunk was often in the top 4, but `top_k 2` and the 0.61 cutoff dropped it. The BM25 fallback was worse still (hit rate 0.41 to 0.44 English, 0.13 Taglish). Users get that fallback today, since the HF embedding call returns HTTP 402.
- This run changes that path in the cloud app. The Run 16 reranker runs on CPU, Adaptive K replaces the fixed cutoff, and the answer model restates messy questions. Run 19 also found an LLM rewrite beats machine translation for Taglish.
- Run 18 relabelled dev d13, d33, d38 and d39 as in scope (India supporting), in `eval/dev/dev_questions_v3.csv`. This run uses the original `eval/dev/dev_questions.csv`, so those four count as out of scope here. After the fix, the app answers d13, d33 and d38 with labeled India guidance and refuses d39. This run scores all four as correct DOH refusals. Under dev v3, d39 would count as a wrong refusal.
- The messy set rewords dev questions. It is not a fresh held-out set. The fresh tests are the stress sets of Runs 17 to 19 (on branches `run18` and later). Run 22 should be scored on them, as Run 20 did for the live app.

## Why

The chatbot answered "Not covered" for questions the DOH CPG does cover. A typo, a jumbled order, Taglish or a short question was enough. The deployed app (`5789b1d`) refused at a fixed score cut before the answer model saw the question. Its HF embedding call also fails (HTTP 402), so the live app searched by keywords with a cut tuned for dense scores.

## What changed

| Part | Before (`5789b1d`) | After (this run) |
|---|---|---|
| Search | One search; top 2 pieces; refuse if the best score is below 0.61 | Search, then the Run 16 reranker (bge-reranker-v2-m3, int8 ONNX, CPU); gate 0.35; Adaptive K in [1, 2] per source |
| Messy wording | No help | The answer model restates the question in clinical English when the best reranker score is below 0.95; the search runs again with both wordings; the app shows "Understood as" |
| Prompt | v3.5 | v3.6: read past typos, short forms and Taglish; refuse only if the topic is absent |
| India pieces | Mixed with DOH pieces in one prompt | DOH first; India pieces alone, with the disclaimer, only when the DOH pieces do not answer |

## Setup

- Dev questions only: 40 clean (29 in scope) and 41 messy rewordings (33 in scope; styles casual, jumbled, Taglish, short, typo). The unseen set is not read.
- Answer model: `qwen/qwen3.8-27b` on Groq. Every model label in the app resolves to it today.
- Judge (Category 04 and 05): `openai/gpt-oss-120b` on Groq, with the Run 16 rubric prompt. Run 16 used Phi-4. Compare before vs after within this run only.
- Category 03: xlm-roberta-base BERTScore and multilingual-e5-base cosine, as in Run 16.
- Search: keyword (the live app). Dense rows for retrieval are in `tables/cat01_retrieval.csv`.

## Results vs course targets

| Category | Metric | Target | Clean before | Clean after | Messy before | Messy after |
|---|---|---|---|---|---|---|
| 01 Retrieval | Precision@K | >= 0.6 | ✗ 0.362 | ✓ 0.759 | ✗ 0.076 | ✗ 0.530 |
| 01 Retrieval | Recall@K (hit rate) | >= 0.8 | ✗ 0.552 | ✓ 0.966 | ✗ 0.152 | ✗ 0.758 |
| 01 Retrieval | F1@K | >= 0.65 | ✗ 0.425 | ✓ 0.828 | ✗ 0.101 | ✗ 0.606 |
| 01 Retrieval | MRR | >= 0.7 | ✗ 0.448 | ✓ 0.914 | ✗ 0.121 | ✗ 0.697 |
| 02 Lexical | ROUGE-1 F1 | >= 0.4 | ✓ 0.427 | ✓ 0.503 | ✗ 0.342 | ✓ 0.454 |
| 02 Lexical | ROUGE-2 F1 | >= 0.2 | ✓ 0.313 | ✓ 0.371 | ✓ 0.220 | ✓ 0.302 |
| 02 Lexical | ROUGE-L F1 | >= 0.35 | ✓ 0.414 | ✓ 0.489 | ✗ 0.322 | ✓ 0.431 |
| 03 Semantic | BERTScore P | >= 0.8 | ✓ 0.869 | ✓ 0.877 | ✓ 0.860 | ✓ 0.874 |
| 03 Semantic | BERTScore R | >= 0.8 | ✓ 0.890 | ✓ 0.912 | ✓ 0.874 | ✓ 0.901 |
| 03 Semantic | BERTScore F1 | >= 0.8 | ✓ 0.879 | ✓ 0.893 | ✓ 0.866 | ✓ 0.887 |
| 03 Semantic | Cosine similarity | >= 0.75 | ✓ 0.872 | ✓ 0.890 | ✓ 0.862 | ✓ 0.885 |
| 04 RAGAS-style | Faithfulness | >= 0.8 | ✗ 0.758 | ✓ 0.904 | ✗ 0.587 | ✓ 0.820 |
| 04 RAGAS-style | Response relevancy | >= 0.8 | ✗ 0.795 | ✓ 0.935 | ✗ 0.637 | ✓ 0.856 |
| 04 RAGAS-style | Context precision | >= 0.7 | ✓ 0.714 | ✓ 0.941 | ✗ 0.496 | ✓ 0.897 |
| 04 RAGAS-style | Context recall | >= 0.8 | ✗ 0.686 | ✓ 0.922 | ✗ 0.458 | ✓ 0.867 |
| 04 RAGAS-style | Factual correctness | >= 0.8 | ✗ 0.787 | ✓ 0.928 | ✗ 0.590 | ✓ 0.827 |
| 05 LLM judge | Correctness (1-5) | >= 4 | ✓ 4.00 | ✓ 4.62 | ✗ 3.24 | ✓ 4.22 |
| 05 LLM judge | Completeness (1-5) | >= 4 | ✗ 3.98 | ✓ 4.50 | ✗ 3.07 | ✓ 4.05 |
| 05 LLM judge | Relevance (1-5) | >= 4 | ✓ 4.20 | ✓ 4.75 | ✗ 3.49 | ✓ 4.41 |
| 05 LLM judge | Coherence (1-5) | >= 4 | ✓ 4.50 | ✓ 4.83 | ✓ 4.02 | ✓ 4.61 |
| 05 LLM judge | Hallucination-free (1-5) | >= 4 | ✓ 4.80 | ✓ 4.92 | ✓ 4.51 | ✓ 4.76 |
| 06 Efficiency | Response latency (s) | <= 15 | ✓ 0.829 | ✓ 0.835 | ✓ 0.759 | ✓ 0.802 |
| 06 Efficiency | Generation speed (tok/s) | >= 5 | ✓ 56.07 | ✓ 61.68 | ✓ 66.33 | ✓ 64.08 |
| 06 Efficiency | Time to first token (s) | <= 3 | ✓ 0.707 | ✓ 0.692 | ✓ 0.627 | ✓ 0.671 |
| 06 Efficiency | Whole question, 2 CPU threads (s) | <= 15 | ✓ 0.546 | ✓ 5.92 | ✓ 0.403 | ✓ 8.09 |
| 06 Efficiency | Tokens per answer | report actual | 1,242 | 1,237 | 1,505 | 1,178 |

Key points:

- Clean after the fix meets every course target in Categories 01 to 06.
- Messy after the fix meets every course target in Categories 02 to 06.
- In-scope questions answered (clean): 79% before, 100% after. Wrong "Not covered": 21% before, 0% after.
- In-scope questions answered (messy): 64% before, 100% after. Wrong "Not covered": 36% before, 0% after.
- Right guideline page shown with the answer: clean 55% to 97%; messy 15% to 76%. Within 2 pages of a gold page after the fix: clean 100%, messy 88%.
- Out-of-scope questions told "Not covered by the DOH CPG": 100% before and after, both sets. Some got labeled India guidance (the designed fallback).
- The ibuprofen question no longer cites the DOH CPG for India advice.

Below target and why:

- Category 01 on the messy set only (P 0.530, R 0.758, F1 0.606, MRR 0.697). The page match is strict. Most misses land on a nearby page of the right section, for example the papaya recommendation on p. 90 to 91 while the gold page holds the numbers on p. 93 to 95. 88% of messy in-scope answers show a page within 2 of a gold page. The answers still meet Categories 02 to 05.
- The messy set is our own stress test. The course targets apply to the 50 unseen queries.

## Folder

| Path | Content |
|---|---|
| `figures/Fig00_Scorecard_vs_targets.png` | All course metrics, before vs after, clean and messy |
| `figures/Fig01` to `Fig06` | One figure per course category, with target lines |
| `figures/Fig07_Understanding_and_refusals.png` | Answered vs "Not covered", right page shown, out-of-scope refusals |
| `figures/Fig08_Messy_by_writing_style.png` | Messy results by writing style |
| `figures/Fig09_Rewrite_trigger.png` | Best reranker score per question and the 0.95 restate line |
| `tables/00_summary_vs_targets.csv` | The scorecard as a table |
| `tables/cat01_retrieval.csv` | Category 01 per system, set and search |
| `tables/answers_summary.csv` | Categories 02 and 06, refusal and page checks |
| `tables/per_query_answers.csv` | Per-question answers, rewrites, outcomes, ROUGE, timings |
| `tables/cat03_semantic.csv`, `tables/cat04_05_judge.csv` | Per-question Category 03, 04 and 05 scores |
| `work/` | Saved Groq replies, judge replies, reranker scores and query vectors. A rerun with these spends no requests |

## Reproduce

Open `notebooks/Denguide_RAG_Group11_Run21_CloudAppQueryUnderstanding.ipynb`. With `SPEND_NEW_REQUESTS = False` it rebuilds every table and figure from `work/` and spends no requests. The scripts are in `scripts/run21_cloud_app/`. To regenerate the answer rows from scratch, check out commit `0df18ca` (the restate rule changed in Run 22).
