# Run 19: Medical-term-preserving query rewrite for Filipino/Taglish

Branch `run19` (built on `run18`). Script: `scripts/run_colab_run19_term_preserving_rewrite.py`.
Notebook: `notebooks/Denguide_RAG_Group11_Run19_TermPreservingRewrite.ipynb` (code embedded; no Drive needed).
No files in `src/` were changed by this run.

## Why

Run 18's translated-query retrieval let 81% of Taglish questions reach the LLM (Run 16: 44%), but the Marian
translator garbles key clinical words ("i-admit" -> "wear them", "tawa-tawa" -> "laugh", "famotidine" ->
"metaidine"), so the right passage was found for only 50% of Taglish questions.

## What changes

Rewriters compared for the **retrieval query only** (the LLM still answers the original question):
`marian` (Run 18), `qwen3b` (Qwen2.5-3B-Instruct, fp16), `qwen7b` (Qwen2.5-7B-Instruct, 4-bit). The LLM rewriters
get one instruction with no examples: rewrite as one English question, keep drug/test/symptom/plant names as written
and add the English or scientific name in parentheses when known. Each rewriter is tried in `max` mode
(original + rewrite) and `mt` mode (rewrite only), plus `orig`.

## Data honesty

- Selection ("tune") set: **dev_v3 + stress_v1**, both already used in Runs 17-18 (19 Taglish questions).
- **stress_v2** is no longer clean for translation decisions: its Taglish translation errors were inspected in Run 18.
- **stress_v3_taglish** (`eval/stress/stress_questions_v3_taglish.csv`, new): 24 Taglish answerable + 8 OOS, drafted
  2026-12-17 on facts not used as Taglish questions before. Some phrasing templates resemble earlier questions
  (max text similarity 0.79), with different facts. **Needs a PDF check by a group member.** This is the clean test.

Selection rule (fixed before any stress_v3 result): tune-set hit rate with precision@K >= 0.60; ties -> MRR ->
smaller avg K -> simpler variant. Gate tuned per variant on the tune set.

## Results

_To fill in after the Colab run._
