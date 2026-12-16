# Run 20: does the live Streamlit Cloud app generalize?

**Question:** the deployed app (branch `deploy/streamlit-cloud`, `src/cloud_rag.py`) had only been checked on the
questions it was tuned on. How does it do on questions it has never seen?

**What was tested:** the live retrieval logic, re-implemented line for line in
`scripts/eval_cloud_pipeline_run20.py`: BGE-M3 query embedding of `normalize_query(q)` (12-word glossary) against the
precomputed `chunks_2docs_bge_m3.npz`, gate cosine >= 0.61, top 2 chunks, `supporting_labeled`. Also the BM25 fallback
the app uses when the HF Inference API call fails. Retrieval only: the Groq LLM answers were not scored.

- dense: run on Colab T4 (2026-12-17). BM25: run on CPU.
- "hit rate" = the right page (and right document, DOH vs India) is among the chunks actually sent to the LLM.

## Results: dense path (what users normally get)

| set | hit rate | in-scope reaching LLM | right chunk in top 4, ignoring gate | out-of-scope refused |
|---|---|---|---|---|
| dev_v3 (tuned on) | **0.818** | 1.000 | 1.000 | 0.571 |
| unseen_old (leaky) | 0.651 | 0.907 | 0.930 | 0.857 |
| stress_v1.1 (fresh) | 0.612 | 0.796 | 0.918 | 0.857 |
| stress_v2 (fresh) | 0.522 | 0.696 | 0.870 | 0.375 |
| stress_v3 Taglish (fresh) | **0.250** | 0.708 | 0.833 | 0.875 |

By question type on fresh sets: new English details 0.60-0.69, India-supporting 0.67, Taglish 0.25-0.40.
On dev, Taglish scores 0.75; on fresh Taglish it is 0.25-0.40.

## Results: BM25 fallback (when the HF API fails)

| set | hit rate | reaching LLM | out-of-scope refused |
|---|---|---|---|
| dev_v3 | 0.515 | 0.788 | 0.857 |
| stress_v1.1 | 0.408 | 0.612 | 0.571 |
| stress_v2 | 0.435 | 0.609 | 1.000 |
| stress_v3 Taglish | 0.125 | 0.333 | 1.000 |

## Conclusions

1. **The live app does not generalize well.** Hit rate drops from 0.82 on its tuning set to 0.52-0.61 on fresh
   English-heavy sets, and to 0.25 on fresh Taglish. The 0.61 cutoff and the glossary fit the dev questions.
2. **The search itself is mostly fine; the settings throw the answer away.** The right chunk is in the top 4 for
   83-92% of fresh questions, but `top_k=2` plus the 0.61 cutoff drop it: 20-30% of fresh in-scope questions are
   refused even though they are answerable.
3. **Out-of-scope refusal is inconsistent** (0.38 on stress_v2, 0.86-0.88 elsewhere): a single cosine cutoff cannot
   separate in-scope from out-of-scope well.
4. **The BM25 fallback is much worse** on everything. If the HF Inference API is rate-limited, users get it silently.
5. Compared with the local reranker app on the same fresh sets: on English-heavy sets the cloud app is worse than
   Run 16 (stress_v1 0.61 vs 0.71, stress_v2 0.52 vs 0.63). On fresh Taglish it beats Run 16 (0.25 vs 0.17) but is
   below Run 18 (0.33) and Run 19 (0.42).

## Suggested next step (not done here; would need a new tune/test split)

The cheapest fix that fits the cloud's memory budget is **calibration rather than new models**: retrieve top 4,
send up to 3-4 chunks, and pick the cutoff on dev_v3 + stress_v1.1 only, then confirm on stress_v2/v3. That uses up
stress_v1.1 as a tuning set. The local reranker pipeline (Runs 18/19) is the stronger long-term option if the
deployment can afford the reranker.
