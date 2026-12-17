# Run 21: re-calibrating the live Streamlit Cloud retrieval (no new models)

Follows Run 20, which found the live app's right chunk is usually in the top 4 but `top_k=2` + cosine cutoff 0.61
lose it on new questions. Run 21 searched only the app's own knobs: cutoff (0.50-0.70), K (1-5), and an optional
"drop chunks more than delta below the top score" rule. Same BGE-M3 vectors, same glossary, no reranker.

- Script: `scripts/run21_cloud_calibration.py` (`--stage dump` needs the BGE-M3 model; `--stage tune` is CPU).
  Run on a Colab CPU runtime (no GPU quota left), 2026-12-17. Query scores matched Run 20 exactly.
- TUNE = dev_v3 + stress_v1.1 (stress_v1.1 is no longer a held-out set). TEST = stress_v2 + stress_v3_taglish.
- Pre-registered rule (in the script docstring, committed before the run): precision >= 0.60 and out-of-scope refused
  >= 10/14 on tune; highest hit rate; ties by MRR, smaller K, larger delta, higher cutoff.
- Retrieval only. The Groq answers were not scored.

## Results

| config | set | hit rate | in-scope reaching LLM | out-of-scope refused | avg chunks sent |
|---|---|---|---|---|---|
| live (0.61, K2) | stress_v2 | 0.522 | 0.696 | 3/8 | 1.39 |
| live (0.61, K2) | stress_v3 Taglish | 0.250 | 0.708 | 7/8 | 1.42 |
| **Run 21 pre-registered (0.59, K1)** | stress_v2 | 0.565 | 0.891 | 3/8 | 0.89 |
| **Run 21 pre-registered (0.59, K1)** | stress_v3 Taglish | 0.292 | 0.833 | **5/8** | 0.83 |
| *post hoc (0.63, K4)* | stress_v2 | 0.587 | 0.609 | 7/8 | 2.43 |
| *post hoc (0.63, K4)* | stress_v3 Taglish | 0.375 | 0.458 | 8/8 | 1.83 |

On the tune sets: live 0.695 hit; pre-registered 0.634; post hoc 0.756.

## What happened

1. **The pre-registered rule backfired.** The precision >= 0.60 floor was copied from the reranker runs. The live app
   itself only has 0.44 precision, so the floor forced K=1. The chosen setting sends one chunk, gains about 4 points
   of hit rate on both test sets, and lets more answerable questions through. But it refuses fewer off-topic Taglish
   questions (5/8 vs 7/8), and it is *below* the live app's hit rate on the tune set.
2. **Exploratory (not clean): K4 with cutoff 0.63.** Dropping the precision floor (a rule change made after seeing
   result 1; selection still used only tune data) gives the biggest hit-rate gains (+6.5 points stress_v2, +12.5
   Taglish) and better off-topic refusal (7/8, 8/8). But it refuses more answerable questions (only 46% of fresh
   Taglish reach the LLM), and most of the 2-4 chunks sent are not relevant, so the LLM has to pick the right one.
   Because the rule was changed after one look at the test sets, these test numbers are optimistic.
3. **Knob-turning has a ceiling.** Every setting trades answerable-question refusals against off-topic refusals.
   One cosine cutoff cannot separate them well, especially for Taglish. That matches Runs 17-19 on the local app.

## Recommendation

Do not change the live app on retrieval numbers alone. Neither setting is a clear win, and answer quality with more
chunks is unmeasured. If the group wants one change, K4 / 0.63 is the more promising one, but it needs (a) a fresh
test set it has never seen and (b) Groq answers scored on it before deploying. Bigger gains need something the
cutoff can't do: a reranker or better query handling for Taglish (see Runs 18-19).
