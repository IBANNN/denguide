# Run 22: cloud app, restate every question (dev set)

Status: messy dev retrieval (Category 01) done with real rewrites. Answers, judge scores and the clean dev set wait for the Groq daily quota.

Branch `fix/query-understanding`, built on Run 21 (`0df18ca`). Scripts: `scripts/run21_cloud_app/` (shared with Run 21).
Runs 17 to 20 are on branches `run17` to `run20`. See the Run 21 README for how this work relates to them.

## Why

Run 21 left one gap: Category 01 on the messy dev set (P 0.530, R 0.758, F1 0.606, MRR 0.697).
A per-question check of its 33 messy in-scope questions (`tables/run21_messy_ranking_diagnosis.csv`) showed:

- The right page was in the reranker's candidates for 33 of 33. The first search is not the problem.
- The reranker ranked it first for 21, second for 5 and third to seventh for 7.
- The reranker is overconfident on raw messy wording. It gave 0.97 to 0.99 to the top piece of short or casual questions with the right page at rank 3 to 7.
- So the 0.95 restate rule skipped them. 5 of the 8 misses were never restated.
- One miss (m04b) was skipped for another reason. An India piece scored above 0.95. The best DOH piece scored 0.938.

## What changed

| Part | Run 21 | Run 22 |
|---|---|---|
| Restate rule | Only when the best piece of any source scores below 0.95 | Every question (`rewrite_skip_score = None`) |
| Flow | Search, rerank, restate, search and rerank again | Restate, then one search with both wordings and one rerank |
| Threshold mode (optional) | Best piece of any source | Best DOH piece only, since DOH answers come first |

The gate (0.35), Adaptive K in [1, 2] (second piece at 0.95), Prompt v3.6 and the DOH-first answers stay as in Run 21.

## Results so far: messy dev, Category 01 (`tables/cat01_messy_run21_vs_run22.csv`)

| Metric | Target | Run 21 | Run 22 |
|---|---|---|---|
| Precision@K | >= 0.60 | ✗ 0.530 | ✗ 0.591 |
| Recall@K (hit rate) | >= 0.80 | ✗ 0.758 | ✓ 0.909 |
| F1@K | >= 0.65 | ✗ 0.606 | ✓ 0.697 |
| MRR | >= 0.70 | ✗ 0.697 | ✓ 0.818 |
| Questions restated | | 13 of 33 | 33 of 33 |

Precision is 0.009 below target. One more question with two right pieces would clear it.

## What else was tried (offline, cached scores; `tables/offline_whatif_cat01.csv`)

- A stricter second-piece cutoff (0.98 to 0.999). It trades precision for recall. Only 0.995 clears precision on messy, and 0.999 drops it again. A single knife-edge cutoff would fit these 33 questions, so it was not chosen.
- Rank by the reranker plus a share of the keyword score. Worse on both sets.
- Rank by the mean or the max of the reranker score for the original and the restated question. No gain.
- A second piece only from the same guideline question as the first. No gain. The wrong second pieces already come from the right guideline question, one or two pages away.
- Restate thresholds on the best DOH piece (0.95, 0.98, 0.99). Below 0.99 gives the same messy result as every question. Every question was chosen, since it needs no threshold.

## Honesty notes

- The restate rule was chosen on the messy dev set. That set rewords dev questions, so it is not a clean test.
- The clean tests are the fresh stress sets of Runs 17 to 19 (`stress_questions_v1_1`, `_v2`, `_v3_taglish`, on branch `run18` and later). Run 20 scored the live cloud app on them. Scoring Run 22 on the same sets gives a direct comparison. They are used for testing only.
- Run 19 warns that LLM rewrites can change facts (for example a day count or a plant name). Run 22 searches with both wordings but reranks against the restated one. A rank by the max of both reranker scores gave the same dev results and guards against a wrong rewrite. It costs about twice the reranker time on CPU.

## Cost

- One more Groq request per question. The free tier allows about 100 a day per model, so about 45 questions a day instead of about 70.
- Restated questions get one rerank pass instead of two. Clear questions gain the restate call (about 0.6 s).

## To do

1. Answers for the 18 messy questions whose pieces changed, and 25 clean questions (23 need a rewrite). About 70 answer requests.
2. Category 03, the judge (about 43 judge requests), the timing bench, the figures and the notebook, as in Run 21.
3. Clean dev Category 01 with every question restated (needs the 23 rewrites).
4. Score the fresh stress sets, retrieval first (one rewrite per question, about 140 requests over two days).

## Files

| Path | Content |
|---|---|
| `tables/cat01_messy_run21_vs_run22.csv` | Messy dev Category 01, Run 21 vs Run 22 |
| `tables/run21_messy_ranking_diagnosis.csv` | Run 21 messy questions: rank of the right page, scores, pieces used |
| `tables/offline_whatif_cat01.csv` | Every offline variant tried, with the one chosen |
| `work/` | Saved Groq replies (Run 21 plus the new rewrites), judge replies, reranker scores, Run 21 "before" answers, partial Run 22 answers |
