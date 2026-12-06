# Denguide - Streamlit UI Implementation Plan

## 1. Files

- Modify: app.py (UI layer only).
- Create: .streamlit/config.toml (theme only).
- Create: docs/ui/screenshots/ (before/after evidence), docs/ui/STREAMLIT_UI_IMPLEMENTATION_REPORT.md (after implementation).
- Do NOT modify: src/*, data/*, evaluation datasets, runs/*.
- Dependencies: none added.

## 2. Preservation contract

Keep unchanged: get_index(), get_reranker_cached(), model_slot(), get_llm(); build_rag(index=..., use_reranker=..., reranker=..., source_policy=...) call; DenguideRAG.validate(); rag.retrieve(), rag.relevant(), rag.stream_answer(); REFUSAL; RETRIEVAL_ONLY value; QUICK_PROMPTS labels and question text; radio option values (model names, supporting_labeled, primary_required); session_state.messages structure (new optional key "kind"; old messages default to "answer"); log.info / log.error formats (no raw query text).

## 3. New UI helpers (app.py)

render_header(), render_notice(), render_welcome() -> queued prompt or None, format_citations(text) (display-only coloring), render_sources(hits, title, show_tech), show_message(msg, show_tech).

## 4. Implementation sequence (one verified step at a time)

1. Design system: add .streamlit/config.toml; replace CSS block with token-based scoped CSS.
2. Application shell: header and clinical notice.
3. Welcome screen: welcome text + quick-prompt cards.
4. Conversation: avatars, citation coloring, user tint, composer placeholder.
5. Sources: native badges, bordered numbered entries, escaped/native rendering (fixes S1).
6. Sidebar: five sections + "Show technical details" toggle; move meta/score behind it.
7. Feedback states: st.status retrieval, refusal/retrieval-only/error presentation, "kind" key.
8. Responsive and accessibility pass at four viewports.
9. Regression: uv run pytest -v (16 passed) + Streamlit AppTest smoke test + manual browser check.

Each step: edit -> AppTest smoke run -> visual check -> commit on modernize/denguide.

## 5. Out of scope

RAG logic, prompts, retrieval thresholds, source policy semantics, models, evaluation, notebooks, merging to main.
