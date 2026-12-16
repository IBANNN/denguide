# Run 18: Language-neutral retrieval gate + relabelled dev + second fresh stress set

Branch `run18` (built on `run17`). Script: `scripts/run_colab_run18_language_neutral_gate.py`.
Notebook: `notebooks/Denguide_RAG_Group11_Run18_LanguageNeutralGate.ipynb` (code embedded; runs without Drive).
No files in `src/` were changed; earlier runs and question files are untouched.

## Why

Run 17 (see `runs/Run17_generalization/README.md`) showed:
- Retrieval ranking generalizes: on new questions, hit@3 0.90 and hit@10 about 1.0.
- The reranker-score refusal gate does not. `bge-reranker-v2-m3` gives Filipino/Taglish questions very low scores
  even when the right chunk is ranked first. At gate 0.35, only 30-50% of Taglish stress questions reach the LLM.
- Dev out-of-scope labels are stale since Run 15 added the India NCVBDC chunks, which pushed Run 17's gate to 0.77.

## What changed

1. **Dev v3** (`eval/dev/dev_questions_v3.csv`): d13 (paracetamol dose, India p. 34), d33 and d39 (ibuprofen /
   NSAIDs, India p. 34), d38 (tourniquet test, India p. 18-19) relabelled in-scope with `gold_source`. 33 in-scope / 7 OOS.
   `eval/dev/dev_questions.csv` is unchanged. **Needs a PDF check by a group member.**
2. **Query translation for retrieval only.** Questions with >= 2 common Tagalog function words are translated to English
   with `Helsinki-NLP/opus-mt-tl-en` before dense search and reranking. The LLM still gets the original question.
   The detector flags every Taglish question in all four sets and no English ones.
3. **Three query modes chosen on dev v3** with Run 17's fixed rule: `orig`, `mt`, `max` (union of candidates, reranker
   score = max of original and translated query).
4. **Stress v2** (`eval/stress/stress_questions_v2.csv`): 54 new held-out questions (20 new_detail, 16 taglish,
   6 supporting, 4 rephrase, 8 out_of_scope), drafted 2026-12-17 from the chunk text, on details and phrasings not used
   by dev, unseen or stress v1. OOS topics have zero hits in the corpus (IVIG, mosquito racket, hemodialysis,
   pneumonia antibiotics, vaccine eligibility, dengue in dogs, guyabano, flying). **Needs a PDF check.**
5. **Stress v1.1** (`eval/stress/stress_questions_v1_1.csv`): S54 (ultrasound for plasma leakage) relabelled in-scope,
   since India NCVBDC p. 15 says ultrasonography helps detect plasma leakage. Stress v1 was used for the Run 17
   diagnosis, so stress v2 is the clean test from now on.

Configs compared on the same index: `run16` (frozen), `run17` (frozen: no glossary, K 3, sec 0.95, gate 0.77),
`run18` (chosen on dev v3).

## Results: retrieval stage (Colab T4, 2026-12-17)

Only Stage 1 ran (premium GPUs unavailable on the account). No LLM answers or scores yet.

Run 18 config chosen on dev v3 by the fixed rule: query mode **max**, top_k 5, secondary 0.95, **gate 0.12**, Prompt v4.
(`mt` tied on every metric; the tie-break prefers `max` because it keeps the original query.)

| config | set | precision@K | hit rate | MRR | avg K | answerable passed gate | OOS refused at gate |
|---|---|---|---|---|---|---|---|
| run16 | dev_v3 | 0.621 | 0.818 | 0.758 | 1.61 | 0.909 | 1.000 |
| run16 | **stress_v2** | 0.576 | 0.630 | 0.609 | 0.96 | 0.783 | 0.875 |
| run17 | **stress_v2** | 0.500 | 0.565 | 0.543 | 0.87 | 0.630 | 1.000 |
| run18 | dev_v3 | 0.630 | 0.939 | 0.849 | 3.00 | 1.000 | 0.857 |
| run18 | **stress_v2** | 0.628 | **0.696** | **0.674** | 1.20 | **0.913** | **0.250** |
| run16 | stress_v1 | 0.633 | 0.714 | 0.704 | 1.08 | 0.857 | 1.000 |
| run18 | stress_v1 | 0.663 | 0.755 | 0.745 | 1.37 | 0.918 | 0.857 |
| run16 | unseen_old | 0.628 | 0.837 | 0.779 | 1.63 | 1.000 | 0.571 |
| run18 | unseen_old | 0.536 | 0.814 | 0.752 | 2.37 | 0.977 | 0.429 |

stress_v2 by question type:

| type | n | run16 hit / passed gate | run17 hit / passed gate | run18 hit / passed gate |
|---|---|---|---|---|
| new_detail | 20 | 0.85 / 1.00 | 0.85 / 0.95 | 0.85 / 1.00 |
| supporting | 6 | 0.83 / 1.00 | 0.83 / 1.00 | 0.83 / 1.00 |
| rephrase | 4 | 0.50 / 0.75 | 0.50 / 0.50 | 0.50 / 0.75 |
| **taglish** | 16 | 0.31 / 0.44 | 0.13 / 0.13 | **0.50 / 0.81** |
| out_of_scope refused | 8 | 0.875 | 1.000 | **0.250** |

### What this shows

1. **Translation fixes most of the Taglish gate problem.** On the clean test set, Taglish questions reaching the LLM went
   from 44% (Run 16) to 81%, and the right passage ranked in the top K from 31% to 50%. English results are unchanged.
2. **The gate no longer refuses out-of-scope questions; that job moves to the LLM.** Gate 0.12 (needed on dev v3 to let
   every answerable Taglish question through) refuses only 2 of 8 stress_v2 out-of-scope questions; their top scores
   are 0.05-0.50, against 0.01-0.34 on dev v3. Prompt v4 rule 6 must refuse the rest. This can only be checked in the
   generation stage. If the LLM doesn't refuse them, a gate around 0.35 on the `max` scores would have refused 7 of 8
   here, but choosing that from stress_v2 would contaminate it.
3. **Machine translation garbles key medical words**, which caps the Taglish gain: "i-admit/i-ospital" became "wear
   them" (T30, T32), "tawa-tawa" became "laugh" (T33), "famotidine" became "metaidine" (T34). The admission-sign
   questions T30-T32 still fail retrieval. A clinical-term-preserving rewrite (protect English/medical tokens before
   translating, or an LLM rewrite) is the next step.
4. Rephrased English questions (4) are still weak at hit 0.50 for every config; the sample is too small to act on.

### Next

- Generation + scoring on a G4/A100 for `run18` vs `run16` on stress_v2, to measure LLM-level refusal of the 6 OOS
  questions that pass the gate, and answer quality on the newly admitted Taglish questions.
- Protect medical terms during translation (Run 19 candidate), chosen on dev only.

## Streamlit app (local / GPU mode)

`app.py` on this branch uses the Run 18 pipeline when the reranker toggle is on (`src/rag_run18.py`:
translated-query "max" retrieval, K 5 / sec 0.95 / gate 0.12, Prompt v4); dense-only mode still uses
`src/rag.py`. With technical details on, the answer footer shows the English search query used.
Tests: `tests/test_run18.py` (6 new tests; full suite 22 passed on CPU).

The Streamlit Cloud deployment (`deploy/streamlit-cloud`) was **not** changed. It ranks with dense BGE-M3
cosine (no reranker), and on dev v3 translation did not help that path (hit@2 0.79 with translation vs 0.82
without; tuned cutoff 0.60 vs current 0.61), so by the dev-only rule it keeps its current retrieval.
