---
title: Denguide
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Dengue guideline lookup (DOH CPG 2023 + India NCVBDC 2023)
---

# Denguide (Run 18 pipeline, CPU + Groq)

Retrieval-augmented lookup over the Philippine DOH Dengue CPG (2023), with India NCVBDC (2023) as a labeled
supporting source. Filipino/Taglish questions are also searched in English (Marian tl->en), candidates are re-scored
by the BGE reranker, and answers are written by an LLM on Groq using Prompt v4.

Set the Space secret `GROQ_API_KEY`. Without it the app runs in retrieval-only mode.
Built from branch `run22` of IBANNN/denguide with `scripts/build_hf_space.sh`. Not a substitute for clinical judgement.
