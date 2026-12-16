# Run 17: Generalization fix + fresh held-out stress set

Status: **ready to run on Colab** (G4 96 GB or A100-80GB). Notebook: `notebooks/Denguide_RAG_Group11_Run17_Generalization.ipynb`.
Script: `scripts/run_colab_run17_generalization.py`. No files in `src/` were changed; Runs 01-16 are untouched.

## Why

The app and the pipeline do not generalize to new questions even though Runs 12-16 pass 19/19 rubric targets.
Cause found in the code and run history:

1. **The unseen set leaked into tuning.** Commit `bd5740f` ("Run 12 target fixes") added glossary entries copied from
   unseen questions U38 and U50, two of them with answer keywords:
   `"pitong araw" -> "7 days more than 5 days after symptom onset IgM IgG"`, `"lampas limang araw"`, `"sapat na ba"`,
   `"hindi magka-dengue"`. None appear in the dev set. The secondary cutoff 0.95 and Prompt v3.3 came in the same commit,
   after the unseen results were seen. 34 of the 43 in-scope unseen questions also share gold pages with dev questions.
2. **Retrieval sends one chunk most of the time.** K in [1,2] with secondary 0.95: 18 of 50 unseen questions got exactly
   one chunk of about 350 words.
3. **Prompt v3.5 is tuned for ROUGE.** 40-word cap; rule 6 refuses whenever the question names something the excerpt
   doesn't; the system prompt still says the excerpts are DOH-only.
4. **The glossary is an exact-word lookup.** `batang`, `painumin`, `anim`, `isang linggo` get no help; the test phrasing
   gets the answer injected.
5. **Refusal detection bug (Runs 15-16).** `"not covered by the" in answer` also matches the supporting-source disclaimer,
   so India-only answers were counted as refusals.
6. **Stale dev label.** `d39` (ibuprofen for a child) is labelled out-of-scope, but the India NCVBDC chunk added in
   Run 15 says to avoid NSAIDs. Not changed here (dev set is a groupmate's file); flagged for review.

## What changed

| | Run 16 (frozen baseline) | Run 17 |
|---|---|---|
| Glossary | as-is | `none` or `run16_minus_leaked` (only the 4 leaked keys removed; nothing added), chosen on dev |
| Retrieval | K in [1,2], secondary 0.95 | K in 1-5 x secondary in {off, 0.1, 0.3, 0.5, 0.7, 0.95}, chosen on dev |
| Gate | 0.35 | `tune_cutoff` on dev |
| Prompt | v3.5 | **v4**: two-source wording, answer when partly covered, <= 100 words |
| Refusal detection | substring match | starts-with match, supporting disclaimer excluded |
| Relevance (stress) | page only | page + source (`gold_source`), because DOH and India page numbers overlap |

Selection rule (fixed before any stress result): highest dev hit rate with dev precision@K >= 0.60; ties -> higher MRR
-> smaller average K -> no glossary.

## Question sets

| Set | File | n | Role |
|---|---|---|---|
| dev | `eval/dev/dev_questions.csv` | 40 | choose Run 17 settings only |
| unseen_old | `eval/unseen/unseen_50_from_run16.csv` | 50 | rebuilt from Run 16 scored CSVs; contaminated, reported for comparison |
| stress | `eval/stress/stress_questions_v1.csv` | 56 | **new held-out set**, never used for tuning |

Stress set v1 (drafted by Claude from the chunk text, 2026-12-16): 29 `new_detail` questions on guideline pages the
old sets mostly skip, 5 `supporting` (India NCVBDC), 10 `taglish` with new wording, 4 `rephrase` (messy clinician
phrasing of core recommendations), 8 `out_of_scope` topics with zero hits in the corpus (Qdenga, Wolbachia, malunggay,
LR vs NSS, doxycycline/leptospirosis, ultrasound, insecticide-treated nets, chikungunya arthritis). Checked against all
90 old questions: max word overlap 0.45 and text similarity 0.74 after replacing one near-duplicate of d39.
**Needs a check against the PDF by a group member** (course requires AI output to be validated).

## Outputs (written by the script)

`dev_selection_sweep.csv`, `configs.json`, `retrieval_summary.csv`, `cached_<config>_<set>.json`,
`<set>_<config>_<model>_raw.csv`, `<set>_<config>_<model>_scored.csv`, `rubric_summary_by_config_set.csv`,
`generalization_summary.csv`.

## Results: retrieval stage (Colab T4, 2026-12-17)

Run on a T4 (premium GPUs unavailable on the account), so only Stage 1 ran. No LLM generation or scoring yet.

Run 17 config chosen on dev by the fixed rule: glossary `none`, top_k 3, secondary 0.95, **gate 0.77**, Prompt v4.

| config | set | precision@K | hit rate | MRR | avg K | in-scope passed gate | OOS refused |
|---|---|---|---|---|---|---|---|
| run16 | dev | 0.638 | 0.862 | 0.793 | 1.76 | 0.966 | 0.818 |
| run16 | unseen_old | 0.628 | 0.837 | 0.779 | 1.63 | **1.000** | 0.571 |
| run16 | **stress** | 0.625 | 0.708 | 0.698 | 1.08 | **0.854** | 0.875 |
| run17 | dev | 0.621 | 0.897 | 0.822 | 2.21 | 0.931 | 0.909 |
| run17 | unseen_old | 0.492 | 0.721 | 0.686 | 1.79 | 0.907 | 0.714 |
| run17 | **stress** | 0.524 | 0.604 | 0.594 | 0.98 | **0.688** | 1.000 |

**Run 17 as pre-registered is worse than Run 16 on the stress set** (more in-scope questions refused at the gate).
It is reported as is; the rule is not changed after seeing stress results.

### Diagnosis (stress set, in-scope, before the gate)

| glossary | reranker top score | hit@1 | hit@3 | hit@10 | passes gate 0.35 | passes gate 0.77 |
|---|---|---|---|---|---|---|
| run16 | 0.781 | 0.750 | 0.896 | 0.979 | 0.854 | 0.708 |
| run16_minus_leaked | 0.781 | 0.750 | 0.896 | 0.979 | 0.854 | 0.708 |
| none | 0.751 | 0.771 | 0.896 | 1.000 | 0.812 | 0.688 |

By type (glossary none): new_detail top score 0.89, hit@3 0.97 · supporting 0.85, 1.00 · rephrase 0.87, 0.75 ·
**taglish 0.25, hit@3 0.70, passes gate 0.35 only 30%**.

1. **Retrieval ranking generalizes.** hit@3 is 0.90 and hit@10 about 1.0 on the new questions. The ranking is not the problem.
2. **The score gate is the problem, and it hits Taglish hardest.** `bge-reranker-v2-m3` gives Taglish-question /
   English-chunk pairs very low scores even when the right chunk is ranked first (S35: rank 1 correct, score 0.04).
   With gate 0.35, half the Taglish stress questions are refused before the LLM sees them.
3. **The dev out-of-scope labels are stale**, which pushed the gate to 0.77. Since the India NCVBDC chunks were added
   (Run 15), several "out-of-scope" dev questions are answerable: d13 paracetamol dose (India p. 34, score 0.629),
   d38 tourniquet test (India p. 19-20, score 0.962), d33 and d39 ibuprofen/NSAIDs (India p. 34).
4. **The 4 leaked glossary entries do nothing for new questions** (identical stress numbers with and without them);
   they only help their own unseen questions.
5. Stress out-of-scope top scores: all <= 0.04 except one at 0.46. The gate is needed for refusals, but it must be
   set from correctly labelled data and must not depend on the query language.

### Proposed Run 18 (needs group approval)

- Relabel dev d13, d33, d38, d39 as in-scope (India supporting) after checking the PDF; re-tune the gate on fixed dev.
- Gate on a language-neutral score: translate or rewrite Filipino/Taglish queries to English before reranking
  (LLM query rewrite), or gate on the max of dense cosine and reranker score.
- Because the stress set was used for this diagnosis, write a second fresh set (stress v2) for the final report.
