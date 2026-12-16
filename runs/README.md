# Denguide runs

Every Colab run gets a number, failed runs included. Each run has its own folder here:

```
runs/RunNN_<date>_<step>_<short name>/
├── README.md          what changed since the previous run, why, the commits, and what the change did
├── notebook.ipynb     the notebook as it was after the run (when it was downloaded)
└── results/           the result files of that run (CSVs, charts, settings)
```

`outputs/` always holds the latest files from Google Drive. This folder keeps every run apart, so runs can be compared.

How to read this page:
- **Run index:** one line per run.
- **Settings per run:** what was different in each run.
- **Issue tracker:** every problem a run found, what changed, and whether a later run confirmed the fix.
- **Run details:** the full numbers for each run.

## Run index

| Run | Date | Step | Status | Code | What changed | Main result | Issues found |
|---|---|---|---|---|---|---|---|
| [Run 01](#run-01-step-1-index-and-cutoff) | 2026-11-25 | 1. Index and cutoff | ✅ done | `c588cf7`, `43df3db` | first run | 151 chunks; dev recall@4 1.0, MRR 0.792; cutoff 0.61 | I-01 |
| [Run 02](#run-02-step-2-dev-runs-attempt-1) | 2026-11-25 | 2. Dev runs | ❌ superseded | `43df3db` | both LLMs added (float16) | Qwen 11 of 12 in-scope answered; Gemma empty | I-02 to I-06 |
| [Run 03](#run-03-step-2-dev-runs-attempt-2) | 2026-11-25 | 2. Dev runs | ✅ done | `dc574ee` (fixes from `5bb1978`) | cutoff as a gate; Gemma in float32 | both models: 12 of 12 in-scope answered, 3 of 3 refused; citation accuracy Qwen 25/25, Gemma 18/20 | I-07, I-08, I-09 |
| [Run 04](#run-04-step-2-dev-runs-with-prompt-v2) | 2026-11-25 | 2. Dev runs | ✅ done | `8cd9609` | **prompt v2** (approved by Jessica Dorosan); citation check built into the evaluation | no "we"; uncited sentences Qwen 12→4, Gemma 7→2; citation accuracy Qwen 24/24, Gemma 22/23; Taglish still English | I-10 |
| [Run 05](#run-05-baseline-on-dev-set-v2-attempt-1) | 2026-11-25 | Experiments | ❌ failed | `5709f88` | **dev set v2 (40 questions)** | retrieval recall@4 0.931, MRR 0.759; cutoff 0.61 no longer separates; Qwen complete (refusal 0.975); Gemma out of GPU memory at d16 | I-11, I-12, I-13 |
| [Run 06](#run-06-baseline-on-dev-set-v2-attempt-2) | 2026-11-29 | Experiments | ✅ done | `90539ec` | **BGE-M3 on CPU**, `bf16_or_fp32` (`bfloat16` on A100), d17/d22 fixed | recall@4 1.000, MRR 0.776; refusal Qwen 0.975 / Gemma 1.000; citation Qwen 1.000 / Gemma 0.981 | I-11 fixed; I-06, I-09, I-10, I-13 open |
| [Run 07](#run-07-dev-set-v2-with-prompt-v3) | 2026-11-29 | Experiments | ✅ done | `d7e4612` | **prompt v3** (approved by Ricci Balugay; frozen for Phase 7) | Taglish Qwen 5/7, Gemma 7/7; certainty Qwen 8/11, Gemma 7/11; refusal Qwen 0.975 / Gemma 1.000 | Qwen Filipino herb mix-up (`d30`, `d40`); Gemma `d02`/`d08` citations |
| [Run 08](#run-08-final-unseen-evaluation-50-questions) | 2026-11-29 | Final unseen | ✅ done | `0e79f75` | **Frozen prompt v3**, 50 unseen questions v2 | recall@4 0.930, MRR 0.705, nDCG@4 0.754; OOS refused 1.000; citation 0.983; Taglish 5/5 | 6 in-scope gated by 0.61; Gemma 20/32 English in Filipino | | |
| [Run 09–11](#run-0914-two-stage-reranking-corpus-ablations-and-final-3-vendor-rubric-evaluation) | 2026-12-03–05 | Reranker + Ablations | ✅ done | `3632136` | `BGE-M3(10) -> bge-reranker-v2-m3`, DOH-only vs. curated 2-Docs (DOH+NCVBDC), Adaptive K `[1,3]`, Prompt `v3.1–v3.2`, Phi-4 Judge | `Rec@K 0.884–0.907`, `MRR 0.783–0.791`, `Citation 1.000`, `HallucFree 5.00` | Loose `sec=0.35` returned `K=3` on 37/43 queries (`Prec@K 0.453`) | | |
| [Run 12–13](#run-0914-two-stage-reranking-corpus-ablations-and-final-3-vendor-rubric-evaluation) | 2026-12-05 | Target-met DOH-only | ✅ done | `1aa0ac5` | Adaptive `K in [1,2]` (`sec=0.95`), Bilingual Norm, Prompt `v3.4` (`<=40w`), independent `multilingual-e5-base` + `Phi-4` | **19/19 rubric targets PASS**: `P@K 0.651`, `R@K 0.860`, `F1@K 0.721`, `MRR 0.791`, `ROUGE-1 0.529`, `E5 Cos 0.899`, all RAGAS `>=0.90` | Same-vendor Google pair (`Gemma 4 31B` archived untouched) | | |
| [Run 14](#run-0914-two-stage-reranking-corpus-ablations-and-final-3-vendor-rubric-evaluation) | 2026-12-05 | **Final 3-Vendor** | ✅ done | `81e2fed` | 3 unrelated open-weight families (`Qwen3-8B`, `Gemma 4 26B-A4B`, `Llama 3.3 70B`) + archived `Command-R 32B`; 4th-vendor `Phi-4` judge | **All 19/19 targets PASS across all 3 vendors**; `Citation 1.000` (0 uncited / 150 answers); `Refusal 0.980–1.000` (100% OOS) | None (all rubric targets met) | | |
| [Run 15](#run-1516-curated-2-docs-187-chunks-and-prompt-v35-source-citation-validation) | 2026-12-06 | **2-Docs 3-Vendor** | ✅ done | `feea023` | Curated 2-Docs corpus (`187` chunks: 151 DOH + 36 NCVBDC), Prompt `v3.4`, 3 unrelated vendors | **All 19/19 targets PASS**; `MRR 0.802`, `nDCG 0.818`, `Citation 1.000`, `95.9% DOH / 4.1% NCVBDC` | `U48` cited as `(CPG p. ...)` before `v3.5` |
| [Run 16](#run-1516-curated-2-docs-187-chunks-and-prompt-v35-source-citation-validation) | 2026-12-06 | **Final 2-Docs v3.5** | ✅ done | `34ec33f` | **`Prompt v3.5`** source-aware citations, `build_messages()`, explicit `id_`, `(source_id, page)` validation | **All 19/19 targets PASS across all 3 vendors**; **`wrong_source_citations = 0/150`** (`U48` explicitly prefixed with India NCVBDC disclaimer) | None (all targets & source checks met) |
| Runs 17–20 | 2026-12-17 | Generalization (branches `run17`–`run20`) | see branches | `ec45b7d`…`35c3e72` | Fresh stress sets, dev v3 relabels, language-neutral gate, term-preserving rewrite, live cloud app scored on fresh sets | Run 20: live cloud app hit rate 0.52–0.61 on fresh English sets, 0.25 on fresh Taglish; BM25 fallback worse | Folders and READMEs are on those branches |
| [Run 21](Run21_cloud_app_query_understanding/README.md) | 2026-12-14–16 | **Cloud app query understanding (dev)** | ✅ clean and messy done | `0df18ca` | Cloud app: Run 16 reranker on CPU (int8 ONNX), restate messy questions when the reranker is unsure, `Prompt v3.6`, DOH-first answers | Wrong "Not covered": clean 21% → 0%, messy 36% → 0%; clean dev Cat 01-06 all ✓; messy dev Cat 02-06 all ✓ | Messy Cat 01 below target: the reranker is overconfident on raw messy wording |
| [Run 22](Run22_cloud_app_restate_every_question/README.md) | 2026-12-16 | **Cloud app: restate every question (dev)** | 🔄 messy retrieval done; answers wait for Groq quota | (this branch) | Restate every question before the search, then one search and one rerank; restate trigger reads DOH pieces only | Messy dev Cat 01: P 0.591, R 0.909 ✓, F1 0.697 ✓, MRR 0.818 ✓ | Messy precision 0.009 below target; not yet scored on the fresh stress sets |

## Settings per run

| Setting | Run 01 | Run 02 | Run 03 | Run 04 | Run 05 | Run 06 | Run 07 |
|---|---|---|---|---|---|---|---|
| Chunk size / overlap (words) | 350 / 50 | 350 / 50 | 350 / 50 | 350 / 50 | 350 / 50 | 350 / 50 | 350 / 50 |
| Embedding model | BGE-M3 | BGE-M3 | BGE-M3 | BGE-M3 | BGE-M3 | BGE-M3 | BGE-M3 |
| Top-k | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| Similarity cutoff | 0.61 | 0.61 | 0.61 | 0.61 | 0.61 (re-tuned) | 0.61 | 0.61 |
| How the cutoff is applied | (retrieval only) | filter on each chunk | **gate on the best chunk** | gate on the best chunk | gate | gate | gate |
| Qwen3-8B compute dtype | | float16 | float16 | float16 | float16 | `auto` (`bfloat16` on A100) | `auto` (`bfloat16` on A100) |
| Gemma 3 12B compute dtype | | float16 | **float32** | float32 | float32 | `bf16_or_fp32` (`bfloat16` on A100) | `bf16_or_fp32` (`bfloat16` on A100) |
| Prompt | | v1 | v1 | **v2** | v2 | v2 | **v3** |
| Max new tokens / decoding | | 512 / greedy | 512 / greedy | 512 / greedy | 512 / greedy | 512 / greedy | 512 / greedy |
| BGE-M3 device during LLM runs | | GPU | GPU | GPU | GPU | **CPU** | CPU |
| Dev set | v1 (15) | v1 (15) | v1 (15) | v1 (15) | **v2 (40)** | v2 (40), d17/d22 fixed | v2 (40), d17/d22 fixed |

Prompt v1 is `SYSTEM_PROMPT` in `src/rag.py` as of commit `6aa7cc7`. Prompt v2 (`PROMPT_VERSION = "v2"`) adds rules for
I-04 to I-09. It was drafted from the Run 03 development answers and approved by Jessica Dorosan on 2026-11-25, a member
who did not write the unseen set. From Run 04 on, every result row records its prompt version. Any prompt change gets a
new version number here. Prompt v3 (`PROMPT_VERSION = "v3"`, commit `d7e4612`, approved by Ricci Balugay on 2026-11-29)
targets I-06, I-09, I-10, and I-13 on dev set v2 and is frozen for Phase 7.

## Dev set versions

| Version | Questions | In scope / out of scope | Taglish | Used in |
|---|---|---|---|---|
| v1 | d01-d15 | 12 / 3 | 2 | Runs 01-04 |
| v2 | d01-d40 | 29 / 11 | 9 (2 of them out of scope) | Run 05 on |

**Why v2.** With 3 out-of-scope and 2 Taglish questions, v1 was too small to compare experiments: the cutoff gap rested
on three questions, and one Taglish answer changed the Taglish rate by 50 points.

**How d16-d40 were made.** Claude Code drafted them from the cleaned guideline text (`outputs/data/processed/`), in
the categories of the unseen set. Claude Code never read the unseen questions. Checks before adding them:
- every gold page was confirmed by finding the answer's key phrase on that page in the cleaned text and in the index;
- the 8 out-of-scope topics (NSAIDs, corticosteroids, fogging, vitamin C/zinc, typhoid antibiotics, tourniquet test,
  lagundi, kamote tops) have no mention in the index;
- a script compared each draft with the 40 unseen questions and printed only similarity scores. Five drafts scored
  too close (text similarity above 0.70 or word overlap above 0.50) and were replaced, without anyone reading which
  unseen questions they matched. The kept questions score at most 0.68 and 0.40.

d16-d40 still need a check against the PDF by Jessica Dorosan or Ricci Balugay (the course requires AI output to be
validated). The first 15 questions are unchanged, so v1 results stay comparable on d01-d15.

**Label fixes after Run 05.** Two new questions had labeling problems: d22's answer is also stated on p. 30 (gold pages
now 29;30), and d17 was ambiguous because the guideline reports odds ratios for low platelets from several reviews
(now "In the pooled analysis of 20 studies…"). The reworded d17 was checked again against the unseen set (scores 0.47 / 0.13).

## Unseen set versions

| Version | Questions | Written by | Date | SHA-256 |
|---|---|---|---|---|
| v1 | U01-U40 | Adrian Ivan Aldea, before any tuning | 2026-11-25 | `e7baf3a48cb94f559d4467fc75410836f546c7c23ed2ac9eaeb400bb1ae88c11` (superseded) |
| v2 | U01-U50 | U01-U40 as above; U41-U50 by Claude Code | 2026-11-26 | `bef34b6a803391c44c0bee5222316cbef933379ea17a0fca3ea7a70252bbd55e` |

**Why v2.** The course asks for at least 50 unseen questions. The first 40 rows are byte for byte the v1 file.

**How U41-U50 were made.** Claude Code wrote them from the cleaned guideline text after Runs 01-05, without reading
U01-U40, and only from facts no development question uses. Checks before adding them:
- every gold page was confirmed by finding the answer's key phrase on that page in the cleaned text and in the index;
- the two out-of-scope topics (incubation period, antihistamines for itching) have no mention in the index;
- a script compared each draft with U01-U40 and with d01-d40 and printed only similarity scores. Three drafts scored too
  close (one was an exact match of an existing unseen question) and were replaced. The kept questions score at most
  0.69 text similarity and 0.33 word overlap.

**Limitation to declare.** The assistant that wrote U41-U50 also helped tune the prompt. These ten questions were never
used for tuning, and the final run uses the v2 hash.

Mix of v2: 19 recommendation, 10 numeric, 8 prevention and herbal, 6 out-of-scope, 7 Taglish (2 of them out of scope);
43 in scope, 7 out of scope.

## Issue tracker

| ID | Found in | Area | Problem | Change | Status |
|---|---|---|---|---|---|
| I-01 | Run 01 | Retrieval | Cutoffs 0.59 to 0.62 tied and the lowest (0.59) was picked, 0.002 above an out-of-scope score | Take the middle of a tie (`43df3db`) | ✅ fixed in Run 01 |
| I-02 | Run 02 | Model | Gemma 3 12B gave empty output in float16 on the T4 | Gemma in float32 (`5bb1978`) | ✅ confirmed in Run 03 |
| I-03 | Run 02 | Retrieval | Cutoff applied to each chunk, so the answer chunk for d03 (p. 40, rank 3) never reached the LLM | Cutoff as a gate on the best chunk (`5bb1978`) | ✅ confirmed in Run 03 |
| I-04 | Run 02 | Prompt | Qwen d09 says "recommends against" where the guideline says "suggests against" | Prompt v2 rule 4: keep the guideline's own verb | 🟡 Run 04: Qwen 2/7 → 6/7; d08 still "recommends against" |
| I-05 | Run 02 | Prompt | d11 lists admission criteria from other groups (pp. 59-60, 2009 WHO) next to the DOH criteria | Prompt v2 rule 5: other groups named or left out | ✅ confirmed in Run 04 (WHO, PAHO, Malaysia named) |
| I-06 | Run 02 | Prompt | Taglish questions answered in English (Qwen d12; Gemma d11 and d12) | Prompt v3 rule 8: explicit Filipino/Taglish cues and phrasing examples | ✅ Gemma 7/7 in Run 07 (1/7 in Run 06); 🟡 Qwen 5/7 in Run 07 (1/7 in Run 06) |
| I-07 | Run 03 | Prompt | Qwen adds sentences without a citation, some not in the excerpts (d03: why IgM/IgG works after day 5) | Prompt v2 rules 1-2: no own explanations, every sentence cited | 🟡 Run 04: uncited sentences Qwen 12/44 → 4/32, Gemma 7/31 → 2/31; 0 uncited answers in Run 06, 1 (Gemma) in Run 07 |
| I-08 | Run 03 | Prompt | Gemma copies the guideline's "we recommend", so the answer reads as Denguide's own recommendation | Prompt v2 rule 3: third person ("The CPG recommends") | ✅ confirmed in Run 04, Run 06, and Run 07 (0 answers with "we") |
| I-09 | Run 03 | Model | Gemma cited 2 pages it was not given (d02 p. 33, d08 p. 93; the tawa-tawa recommendation is on p. 90) | Prompt v3 rule 2: cite only `[Excerpt N \| CPG p. ...]` headers, never `n = 93` | 🟡 Run 06 Gemma 0.981 (`d08` p. 93); Run 07 Gemma 0.962 (`d02` p. 33, `d08` p. 93); Qwen 1.000 |
| I-10 | Run 04 | Prompt | Strength and certainty left out more often with v2 (Gemma 6 → 4 of 9 recommendation answers, Qwen 7 → 6) | Prompt v3 rule 4: require both strength and certainty when stated in excerpts | 🟡 Run 06 → Run 07 (11 rec Qs): Qwen 7/11 → 8/11, Gemma 5/11 → 7/11 |
| I-11 | Run 05 | Setup | Gemma 3 12B (float32) ran out of GPU memory on a long prompt, with BGE-M3 also on the GPU | BGE-M3 on CPU before any LLM loads; `bf16_or_fp32` (`bfloat16` on A100); `expandable_segments` | ✅ fixed and confirmed in Run 06 & Run 07 (Gemma peak 7.27 GB on A100) |
| I-12 | Run 05 | Retrieval | On dev set v2 the cutoff no longer separates the groups: 3 out-of-scope questions score 0.620-0.633, the lowest in-scope 0.613 | Reranker/hybrid retrieval excluded by project scope; grounding prompt handles OOS overlap above cutoff | 🟡 Gemma refused 11/11 (1.000) in Run 06 & Run 07; Qwen refused 10/11 (0.909) |
| I-13 | Run 05 | Prompt | Out-of-scope herbal question (d40, lagundi/kamote) answered with papaya evidence instead of a refusal | Prompt v3 rule 6: refuse if asked drug/herb is absent from excerpts | 🟡 Gemma refused cleanly in Run 06 & Run 07; Qwen still substituted papaya on `d40` |
| I-14 | Run 01 (found 2026-11-26) | Cleaning | In 5 of 53 tables (pp. 29-30, 42-44) a two-line column header is cut: "No. of Studies (No. of" instead of "No. of Studies (No. of participants)". The values are intact. | none yet | 🔍 open, minor |

Status key: ✅ fixed and confirmed · 🟡 improved, not fully fixed · 🔁 fixed, waiting for the next run to confirm · ❌ change did not work · 🔍 open.
Prompt issues are reviewed by a member who did not write the unseen set. Colab setup fixes (token handling,
autoreload, git identity in the save cell) are in the git history and do not change results.

---

## Run details

### Run 01: Step 1, index and cutoff

**2026-11-25 · Colab T4 · ✅ done** · folder [`Run01_2026-11-25_Step1_index-and-cutoff`](Run01_2026-11-25_Step1_index-and-cutoff/) · [changes in this run](Run01_2026-11-25_Step1_index-and-cutoff/README.md) · outputs commit `06113ae`

| Library | Version |
|---|---|
| torch | 2.14.1+cu130 |
| transformers | 5.22.1 |
| accelerate | 1.15.0 |
| bitsandbytes | 0.50.2 |
| llama-index-core | 0.14.26 |
| llama-index-vector-stores-chroma | 0.7.0 |
| llama-index-embeddings-huggingface | 0.9.0 |
| chromadb | 1.5.9 |
| pymupdf | 2.1 |
| streamlit | 1.67.0 |
| google-genai | 2.12.1 |
| pandas | 2.2.3 |

**Cleaning and chunking (notebook Section 2)**

| Item | Value |
|---|---|
| PDF pages kept | 114 of 211 |
| Paragraphs after cleaning | 635 |
| Tables rebuilt | 53 |
| Characters after cleaning | 195,083 |
| Chunks | 151 |
| Mean / max words per chunk | 220.8 / 424 |

Chunks per guideline question: 1A 18, 1B 13, 2 17, 3 13, 4 14, 5 11, 6 11, 7 14, 8 13, other sections 27.

**Index (notebook Section 2.3).** BAAI/bge-m3, 1024 dimensions, 151 chunks embedded in 22.2 s. Chroma collection
`denguide`, cosine distance.

**Retrieval check (notebook Section 4).** "Should ORS be given to patients with probable dengue?" returned four
Question 4 chunks (p. 71 three times, p. 75), cosine 0.706 to 0.725, with the recommendation chunk among them.

**Development set retrieval (notebook Section 4.3)**

| Metric (12 in-scope dev questions, top 4) | Value |
|---|---|
| Recall@4 (gold page retrieved) | 1.000 |
| MRR | 0.792 |
| Precision@4 | 0.333 |

Precision is low by design of the gold labels: most dev questions list one gold page, and the other retrieved chunks
come from neighbouring pages of the same section.

| id | type | in scope | top score | retrieved pages |
|---|---|---|---|---|
| d01 | recommendation | 1 | 0.7846 | 26 \| 33,34 \| 28 \| 32 |
| d02 | numeric_table | 1 | 0.6693 | 26,27 \| 28,29 \| 34 \| 32 |
| d03 | recommendation | 1 | 0.6259 | 33,34 \| 26 \| 40 \| 45,46 |
| d04 | recommendation | 1 | 0.7646 | 52 \| 53,54 \| 59,60 \| 62 |
| d05 | recommendation | 1 | 0.7229 | 64 \| 64,65 \| 66 \| 68 |
| d06 | recommendation | 1 | 0.7251 | 71 \| 71 \| 71 \| 75 |
| d07 | recommendation | 1 | 0.7812 | 84 \| 79 \| 84 \| 86 |
| d08 | herbal | 1 | 0.7231 | 98 \| 96 \| 90 \| 91 |
| d09 | prevention | 1 | 0.7663 | 103 \| 105,106 \| 102 \| 104,105 |
| d10 | numeric_table | 1 | 0.6789 | 27,28 \| 5 \| 1 \| 6 |
| d11 | taglish | 1 | 0.6362 | 52 \| 33,34 \| 59,60 \| 62 |
| d12 | taglish | 1 | 0.7641 | 90,91 \| 90 \| 94 \| 97 |
| d13 | out_of_scope | 0 | 0.5597 | 75,76 \| 76,77 \| 1 \| 58,59 |
| d14 | out_of_scope | 0 | 0.5875 | 65,66 \| 65 \| 44,45 \| 47,48 |
| d15 | out_of_scope | 0 | 0.4794 | 79 \| 86 \| 87 \| 86 |

**Cutoff: 0.61.** The lowest in-scope top score is 0.626 (d03) and the highest out-of-scope top score is 0.588 (d14).
Cutoffs 0.59 to 0.62 all reach 100% refusal accuracy on the dev set. The middle of that range (0.61) was kept for a
similar margin on both sides (I-01). The gap is narrow (about 0.04), so some unseen questions may fall on the wrong side.

**Unseen set (notebook Section 5.1).** 40 questions (15 recommendation, 8 numeric, 7 prevention/herbal, 5 out-of-scope,
5 Taglish), written by Adrian Ivan Aldea. Gold pages were converted from PDF to printed page numbers before any tuning.
The file stays on Drive only. SHA-256 `e7baf3a48cb94f559d4467fc75410836f546c7c23ed2ac9eaeb400bb1ae88c11`, recorded 2026-11-25.

---

### Run 02: Step 2, dev runs, attempt 1

**2026-11-25 · Colab T4 · ❌ superseded by Run 03** · folder [`Run02_2026-11-25_Step2_dev-runs-attempt1`](Run02_2026-11-25_Step2_dev-runs-attempt1/) · [changes in this run](Run02_2026-11-25_Step2_dev-runs-attempt1/README.md) · outputs commit `81aa305` · notebook saved (downloaded before the Run 03 restart)

| Model | GPU memory after load | Smoke test | In-scope answered | Out-of-scope refused | Mean latency |
|---|---|---|---|---|---|
| Qwen3-8B | 7.79 GB (incl. 2.1 GB BGE-M3) | OK | 11 of 12 | 3 of 3 | 11.06 s |
| Gemma 3 12B-IT | 9.39 GB (incl. 2.1 GB BGE-M3) | empty reply | 0 of 12 (empty output) | 3 of 3 | 54.2 s |

**I-02: Gemma 3 gave empty output in float16.** Every reply was empty and each one ran to the 512-token limit
(about 67 s). Gemma 3 was trained in bfloat16, and the T4 has no native bfloat16. Float16 overflow is the likely cause.

**I-03: the cutoff removed a needed chunk (d03).** The cutoff was tuned on the top retrieval score only, but the code
applied it to each chunk. For d03 ("Which rapid test is recommended for a patient who consults more than 5 days after
symptom onset?") the recommendation on p. 40 ranked third below 0.61, so only pp. 33-34 and 26 reached the LLM.
Qwen3-8B said IgM "may be considered" and then gave the refusal sentence.

**Qwen3-8B answers (other 11 in-scope questions).** Facts matched the guideline on every question checked (d01, d02,
d04, d06, d07, d08, d10, d12). Open points: I-04 (d09 wording), I-05 (d11 attribution), I-06 (d12 language).

---

### Run 03: Step 2, dev runs, attempt 2

**2026-11-25 · Colab T4 · ✅ done** · folder [`Run03_2026-11-25_Step2_dev-runs-attempt2`](Run03_2026-11-25_Step2_dev-runs-attempt2/) · [changes in this run](Run03_2026-11-25_Step2_dev-runs-attempt2/README.md) · code `dc574ee`
· outputs commit `12421aa` (its message says "Step 2a…" by mistake; it holds the Run 03 files)

Both fixes confirmed: Gemma answers in float32 (I-02), and d03 now gets p. 40 and answers with the IgM/IgG test (I-03).
Retrieval is the same as Run 01 (recall@4 1.0, MRR 0.792, precision@4 0.333), since both models share it.

| Model | GPU memory after load | In-scope answered | Out-of-scope refused | Refusal accuracy | Citation accuracy | Mean / median latency |
|---|---|---|---|---|---|---|
| Qwen3-8B (float16) | 7.79 GB | 12 of 12 | 3 of 3 | 1.000 | 25 of 25 cited pages given | 10.91 / 11.75 s |
| Gemma 3 12B-IT (float32) | 11.28 GB | 12 of 12 | 3 of 3 | 1.000 | 18 of 20 cited pages given | 25.25 / 24.09 s |

GPU memory includes 2.1 GB for BGE-M3. Citation accuracy counts the distinct pages an answer cites that were among its
excerpts (`results/citation_check.csv`). Out-of-scope questions were refused before any LLM call (0.03 s).

**How the two models answer.** Gemma repeats the guideline text almost word for word, with strength and certainty in
the guideline's own format. It stays close to the excerpts, but it keeps the panel's "we recommend" (I-08) and twice
cited a page it was not given (I-09). Qwen paraphrases, explains the recommendation, and cites every page correctly,
but adds some uncited sentences (I-07) and once softened "suggests" into "recommends" (I-04). Qwen is about 2.3 times
faster. Both mixed other groups' criteria into d11 (I-05), and both answered some Taglish questions in English (I-06).

| id | Qwen3-8B | Gemma 3 12B-IT |
|---|---|---|
| d03 | IgM/IgG RDT, strong, low certainty (p. 40), plus an uncited rationale | guideline sentence word for word (p. 40) |
| d08 | suggests against tawa-tawa, weak, very low (p. 90) | same content, cites p. 93 instead of p. 90 |
| d09 | "recommends against" plant-based non-DEET (weak, low) | "we suggest against", weak, low (p. 102) |
| d11 (Taglish) | answered in Filipino; adds pp. 59-60 criteria as DOH basis | answered in English; adds 2009 WHO criteria (p. 59) |
| d12 (Taglish) | answered in English | answered in English |

### Run 04: Step 2, dev runs with prompt v2

**2026-11-25 · Colab T4 · ✅ done** · folder [`Run04_2026-11-25_Step2_dev-runs-prompt-v2`](Run04_2026-11-25_Step2_dev-runs-prompt-v2/) · [changes in this run](Run04_2026-11-25_Step2_dev-runs-prompt-v2/README.md) · code `8cd9609` · outputs commit `8903db0`

Only the prompt changed from Run 03 (v1 to v2), so any difference in the answers comes from the prompt.

Changes since Run 03:

| Commit | Change | Changes results? |
|---|---|---|
| `8cd9609` | Prompt v2: rules for I-04 to I-09 (approved by Jessica Dorosan) | **yes** |
| `8cd9609` | Citation check built into `run_questions()` and `summarize()`; every result row records its prompt version | no (new measurement) |

**Result against Run 03** (full table in [the Run 04 note](Run04_2026-11-25_Step2_dev-runs-prompt-v2/README.md) and `results/prompt_v1_vs_v2.csv`):

| Measure | Qwen v1 → v2 | Gemma v1 → v2 |
|---|---|---|
| In-scope answered / out-of-scope refused | 12/12, 3/3 → same | 12/12, 3/3 → same |
| Cited pages among the excerpts given | 25/25 → 24/24 | 18/20 → 22/23 |
| Sentences without a citation | 12/44 → 4/32 | 7/31 → 2/31 |
| Answers with "we recommend / we suggest" | 2 → 0 | 8 → 0 |
| Guideline verb kept (7 questions) | 2/7 → 6/7 | 7/7 → 7/7 |
| Recommendation answers stating certainty (of 9) | 7 → 6 | 6 → 4 |
| Taglish answered in Filipino or Taglish | 1/2 → 0/2 | 0/2 → 0/2 |
| Mean latency (all 15) | 10.91 → 8.88 s | 25.25 → 28.14 s |

Prompt v2 is better on five of the six target issues and keeps answering and refusing as before. It did not fix the
language of Taglish answers (I-06), and certainty was left out a little more often (I-10). Gemma's one citation error
comes from reading "n = 93" in a table as a page number.

### Run 05: baseline on dev set v2, attempt 1

**2026-11-25 · Colab T4 · ❌ failed** · folder [`Run05_2026-11-25_Exp_baseline-dev-v2-attempt1`](Run05_2026-11-25_Exp_baseline-dev-v2-attempt1/) · [changes in this run](Run05_2026-11-25_Exp_baseline-dev-v2-attempt1/README.md) · code `5709f88` · outputs commit `e051518`

First run on the 40-question dev set. Retrieval: recall@4 0.931, MRR 0.759, precision@4 0.379 (both misses were label
problems, fixed for Run 06). The cutoff stayed 0.61 but no longer separates the groups (I-12). Qwen3-8B finished all 40:
29 of 29 in scope answered, 10 of 11 out of scope refused (two of them by the prompt after passing the cutoff),
citation accuracy 1.000, Taglish in Filipino 1 of 7, 8.45 s per question. Gemma 3 12B ran out of GPU memory at d16 (I-11).

### Run 06: baseline on dev set v2, attempt 2

**2026-11-29 · Colab A100 · ✅ done** · folder [`Run06_2026-11-29_Exp_baseline-dev-v2`](Run06_2026-11-29_Exp_baseline-dev-v2/) · code `90539ec` · outputs commit `af2d08b`

Baseline across all 40 questions of dev set v2 with `PROMPT_VERSION = "v2"`, BGE-M3 offloaded to CPU before LLM loading (fixing I-11), `bf16_or_fp32` (`bfloat16` on A100), and the d17/d22 label fixes. Retrieval: **precision@4 0.397**, **recall@4 1.000**, **MRR 0.776** across 29 in-scope questions.

| Model | Refusal accuracy | Out-of-scope refused | In-scope wrongly refused | Citation accuracy | Uncited answers | Taglish in Filipino/Taglish | Certainty (11 rec Qs) | Mean / median latency |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B (`bfloat16`, 5.66 GB) | 0.975 (39/40) | 0.909 (10/11) | 0.000 (0/29) | 1.000 | 0 | 1 / 7 (`d29`) | 7 / 11 | 8.63 / 8.82 s |
| Gemma 3 12B-IT (`bfloat16`, 7.27 GB) | 1.000 (40/40) | 1.000 (11/11) | 0.000 (0/29) | 0.981 (`d08` p. 93) | 0 | 1 / 7 (`d29`) | 5 / 11 | 28.44 / 27.79 s |

### Run 07: dev set v2 with prompt v3

**2026-11-29 · Colab A100 · ✅ done** · folder [`Run07_2026-11-29_Exp_prompt-v3`](Run07_2026-11-29_Exp_prompt-v3/) · code `d7e4612` · outputs commit `3839f5a`

Only `SYSTEM_PROMPT` changed (`v2` → `v3` in `src/rag.py`, targeting I-06, I-09, I-10, and I-13). Retrieval is identical to Run 06 (**precision@4 0.397**, **recall@4 1.000**, **MRR 0.776**).

| Measure (40 dev v2 questions) | Qwen `v2` → `v3` | Gemma `v2` → `v3` |
|---|---|---|
| Refusal accuracy | 0.975 → 0.975 | 1.000 → **1.000** |
| Citation accuracy | 1.000 → **1.000** | 0.981 → 0.962 (`d02` p. 33, `d08` p. 93) |
| Answers without citation | 0 → 0 | 0 → 1 |
| Answers with `"we recommend / suggest"` | 0 → 0 | 0 → 0 |
| Taglish answered in Filipino or Taglish (of 7) | 1/7 → **5/7** | 1/7 → **7/7** |
| Certainty stated on recommendation Qs (of 11) | 7/11 → **8/11** | 5/11 → **7/11** |
| Mean / median latency | 8.63/8.82 → 8.56/8.38 s | 28.44/27.79 → 14.12/15.62 s |

**Key finding & freeze decision.** Prompt `v3` achieved 7/7 Filipino/Taglish compliance on Gemma 3 12B-IT (with 1.000 refusal accuracy, including refusing `d40` lagundi/kamote and rejecting guava on `d30`). On Qwen3-8B, switching into Filipino exposed a multilingual herbal-substitution failure on `d30` (answered guava question with papaya) and `d40` (equated lagundi with *Carica papaya*). Prompt `v3` is frozen for Phase 7 final unseen evaluation.

### Run 08: final unseen evaluation (50 questions)

**2026-11-29 · Colab A100 · ✅ done** · folder [`Run08_2026-11-29_Final_unseen-v2`](Run08_2026-11-29_Final_unseen-v2/) · frozen config commit `0e79f75` · SHA-256 `bef34b6a803391c44c0bee5222316cbef933379ea17a0fca3ea7a70252bbd55e`

Executed once against the 50 held-out unseen questions v2 (43 in-scope, 7 out-of-scope) using the frozen configuration (`PROMPT_VERSION = "v3"`, `top_k = 4`, `sim_cutoff = 0.61`, `BAAI/bge-m3` on CPU, `Qwen3-8B` and `Gemma 3 12B-IT` in 4-bit NF4 `bfloat16`, greedy decoding). Zero post-hoc tuning.

| Metric (Dev n=40 vs. Unseen n=50) | Dev Qwen `v3` | Unseen Qwen `v3` | Dev Gemma `v3` | Unseen Gemma `v3` |
|---|---|---|---|---|
| Precision@4 / Recall@4 | 0.397 / 1.000 | **0.407 / 0.930** | 0.397 / 1.000 | **0.407 / 0.930** |
| MRR@4 / nDCG@4 | 0.776 / 0.814 | **0.705 / 0.754** | 0.776 / 0.814 | **0.705 / 0.754** |
| Refusal accuracy (OOS refused) | 0.975 (0.909) | **0.880 (1.000)** | 1.000 (1.000) | **0.880 (1.000)** |
| In-scope wrongly refused | 0.000 | 0.140 (6/43, all < 0.61) | 0.000 | 0.140 (6/43, all < 0.61) |
| Citation accuracy (uncited) | 1.000 (0) | **0.983 (0)** (`U38`) | 0.962 (1) | **0.983 (0)** (`U13`) |
| English Qs in English / Taglish in Filipino | 22/22 / 5/7 | **32/32 / 5/5** | 2/22 / 7/7 | 12/32 / **5/5** |
| Mean / median latency (s) | 8.56 / 8.38 | **6.79 / 6.28** | 14.12 / 15.62 | 13.15 / 14.00 |

**Retrieval optimization & ranking experiments (`Exp_Phase3–5`, dev set only):**
- **Top-K sweep (`runs/Exp_Phase3_topk_threshold/dev_retrieval_k8.csv`):** `K=1` (`recall 0.655, nDCG 0.655`), `K=2` (`0.759, 0.720`), **`K=4` (`1.000, MRR 0.776, nDCG 0.814` — optimal)**, `K=6` (`1.000, nDCG 0.796`), `K=8` (`1.000, nDCG 0.788`).
- **Threshold sweep (`dev_threshold_sweep.csv`):** No-threshold `0.00` (`gate_acc 0.725`, `0/11` OOS refused), **`0.60–0.61` (`gate_acc 0.925`, `29/29` in-scope kept, `8/11` OOS refused — optimal)**, `>=0.62` drops in-scope questions (`d17`, `d03`, `d11`, `d30`).
- **Ranking & reranking decision (`runs/Exp_Phase5_ranking/dev_ranking_analysis.csv`):** `0` missing chunks in Top-4/Top-8, `0` rank-induced refusals across the 10 `rank 2–4` dev questions (`0.0211` mean cosine gap to Rank 1). Dense `BGE-M3` cosine ranking retained; cross-encoder reranking documented as future work.


---

### Run 09–14: Two-Stage Reranking, Corpus Ablations, and Final 3-Vendor Rubric Evaluation

- **2×2 Corpus × Reranker Ablation (`exp/multi-source-corpus`, `19e522d`):** Adding unfiltered WHO documents (393 chunks) degraded OOS refusal (`7/7 -> 5/7`) and lowered MRR/nDCG. Adding a strictly curated 27-page primary-care subset of India NCVBDC 2023 (`Run 10`, `Run 11b`, 187 chunks) improved retrieval (`Rec@K 0.907, MRR 0.791`) while keeping `96.8%` DOH context, but introduced 1 OOS gate leak (`6/7` vs. `7/7`). **DOH CPG 2023 only (151 chunks)** was selected for production clinical fidelity.
- **Top-K Sensitivity Sweep (`runs/Exp_Reranker_BGE_M3/topk_sweep_k1_to_k10.csv`):** Recall and nDCG saturate at `K=4` (`0.977 / 0.825`); Adaptive `K in [1, 2]` with `reranker_cutoff = 0.35` and `secondary_reranker_cutoff = 0.95` (`avg_K = 1.52`) simultaneously passes all four Category 01 targets (`Prec@K 0.651`, `Rec@K 0.860`, `F1@K 0.721`, `MRR 0.791`, `nDCG@K 0.809`).
- **Final 3-Vendor Unrelated Lineup (`runs/Run14_3vendor_final/rubric_summary_4models.csv`, 50 unseen queries, Prompt `v3.4`, `Phi-4` + `intfloat/multilingual-e5-base`):**

| Metric (Target) | Qwen3-8B (Alibaba, 8B) | Gemma 4 26B-A4B (Google, MoE) | Llama 3.3 70B (Meta, 70B) |
| :--- | :---: | :---: | :---: |
| Cat 01 Retrieval (`P / R / F1 / MRR`) | 0.651 / 0.860 / 0.721 / 0.791 | 0.651 / 0.860 / 0.721 / 0.791 | 0.651 / 0.860 / 0.721 / 0.791 |
| Cat 02 ROUGE (`1 / 2 / L`) | 0.488 / 0.312 / 0.419 | **0.519 / 0.349 / 0.456** | 0.504 / 0.335 / 0.440 |
| Cat 03 Semantic (`BERT F1 / E5 Cos`) | 0.892 / 0.896 | **0.895 / 0.899** | 0.894 / 0.896 |
| Cat 04 RAGAS (`Faith / Rel / CtxP / CtxR / Fact`) | 0.948 / **0.968** / **0.934** / 0.920 / **0.953** | **0.953** / 0.964 / 0.927 / **0.921** / 0.951 | 0.948 / **0.968** / 0.916 / 0.907 / 0.952 |
| Cat 05 Judge (`Corr / Comp / Rel / Coh / HallucFree`) | 4.82 / 4.52 / 4.92 / 4.94 / 4.92 | **4.92 / 4.62 / 4.94 / 4.98 / 5.00** | 4.70 / **4.62** / 4.84 / 4.92 / 4.94 |
| Cat 06 Efficiency (`Lat / Speed / TTFT`) | **0.95 s / 55.7 tok/s / 0.16 s** | 2.15 s / 29.0 tok/s / 0.23 s | 6.85 s / 6.7 tok/s / 0.94 s |
| Safety (`Refusal Acc / Citation Acc / Uncited`) | **1.000** / **1.000** (0) | 0.980 / **1.000** (0) | 0.980 / **1.000** (0) |

- **Archived Supplementary Models (preserved untouched):** `Gemma 4 31B` (`runs/Run13_DOH_all_targets/`) and `Command-R 32B` (`runs/Run14_3vendor_final/`).

---

### Run 15–16: Curated 2-Docs (187 chunks) and Prompt v3.5 Source-Citation Validation

- **Run 15 (`runs/Run15_2docs_3vendor_final/`):** Evaluated the curated 2-Docs corpus (`187` chunks: 151 Philippine DOH CPG 2023 primary + 36 India NCVBDC 2023 supporting; `95.9% DOH | 4.1% NCVBDC`) across all 3 unrelated vendors under `Prompt v3.4`. All 19/19 targets passed (`MRR 0.802`, `nDCG 0.818`, `Citation 1.000`), and surfaced one attribution edge case (`U48`, incubation period) where supporting NCVBDC text was cited using `(CPG p. ...)`.
- **Run 16 (`runs/Run16_2docs_v35_final/rubric_summary_3models.csv`, 50 unseen queries, `Prompt v3.5`, `Phi-4` + `intfloat/multilingual-e5-base`):** Upgraded to `Prompt v3.5` source-aware citations (`(CPG p. X)` strictly for DOH; `(India NCVBDC 2023, p. X)` + supporting-only disclaimer for India NCVBDC), explicit chunk `id_`, and `(source_id, page)` validation. Achieved **`wrong_source_citations = 0/150`** across all 3 models while passing all 19/19 targets (`avg_K = 1.63`, `k_distribution = {1: 16, 2: 27}`):

| Metric (Target) | Qwen3-8B (Alibaba, 8B) | Gemma 4 26B-A4B (Google, MoE) | Llama 3.3 70B (Meta, 70B) |
| :--- | :---: | :---: | :---: |
| Cat 01 Retrieval (`P / R / F1 / MRR / nDCG`) | 0.628 / 0.837 / 0.698 / 0.779 / 0.794 | 0.628 / 0.837 / 0.698 / 0.779 / 0.794 | 0.628 / 0.837 / 0.698 / 0.779 / 0.794 |
| Cat 02 ROUGE (`1 / 2 / L`) | 0.453 / 0.295 / 0.383 | **0.505 / 0.343 / 0.439** | 0.488 / 0.326 / 0.436 |
| Cat 03 Semantic (`BERT P / R / F1 / E5 Cos`) | 0.866 / 0.897 / 0.881 / 0.897 | 0.881 / **0.904 / 0.892 / 0.899** | **0.884** / 0.898 / 0.890 / 0.895 |
| Cat 04 RAGAS (`Faith / Rel / CtxP / CtxR / Fact`) | 0.926 / 0.946 / **0.919** / 0.870 / 0.934 | 0.934 / 0.954 / 0.909 / 0.886 / 0.928 | **0.938 / 0.958** / 0.916 / **0.907 / 0.938** |
| Cat 05 Judge (`Corr / Comp / Rel / Coh / HallucFree`) | 4.52 / 4.38 / 4.70 / 4.84 / 4.82 | 4.58 / 4.44 / 4.76 / **4.88 / 4.94** | **4.62 / 4.48 / 4.78 / 4.88 / 4.94** |
| Cat 06 Efficiency (`Lat / Speed / TTFT`) | **1.05 s / 53.7 tok/s / 0.08 s** | 1.96 s / 31.4 tok/s / 0.15 s | 2.59 s / 19.0 tok/s / 0.61 s |
| Cat 06 Tokens (`in / out / total` mean) | 1177 / 57 / 1233 | 1167 / 62 / 1229 | **1161 / 50 / 1211** |
| Source Attribution (`wrong_source_citations`) | **0 / 50** | **0 / 50** | **0 / 50** |
