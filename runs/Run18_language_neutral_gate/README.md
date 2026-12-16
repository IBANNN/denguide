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

## Results

_To fill in after the Colab run._
