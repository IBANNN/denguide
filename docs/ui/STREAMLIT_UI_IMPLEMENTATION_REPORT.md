# Denguide - Streamlit UI Implementation Report

Branch: `modernize/denguide` | Streamlit 1.67.0 | Scope: UI/UX modernization only (zero RAG backend edits).

## 1. Summary of Visual Improvements
Modernized Denguide from a banner-heavy prototype into a **Minimalist Clinical Utility** reference tool:
- Replaced the gradient/shadow header banner with a compact left-aligned teal wordmark, purpose subtitle, and subtle 1px divider.
- Refactored the clinical notice into a crisp white card with a 3px teal accent bar and a dedicated bold privacy line.
- Added a structured empty-chat welcome screen with four single-border, left-aligned quick-prompt cards that clear immediately upon submission.
- Upgraded conversation presentation with `:material/person:` and `:material/medical_services:` avatars, light-teal user message tinting, and display-only teal inline citation highlighting.
- Rebuilt retrieved-source cards using native Streamlit `st.container(border=True)` and `st.badge()` with explicit `Primary` (teal + verified icon) vs. `Supporting` (orange + info icon) authority labels and disclaimers.
- Reorganized the sidebar into five plain-language sections (`Answer model`, `Retrieval settings`, `Source policy`, `Knowledge base`, `Conversation`) and moved raw similarity scores, gate parameters, and latency behind an opt-in `Show technical details` toggle.
- Differentiated system states using `st.status` for retrieval, `st.warning` for refusals, `st.info` for retrieval-only mode, and `st.error` for failures, persisted via a `kind` field in message history.

## 2. Design Decisions & Rationale (Approved D1-D4)
- **D1 (`.streamlit/config.toml`):** Native light clinical theme (`#0F766E` primary, `#F8FAFC` background, `#F1F5F9` sidebar, `#1E293B` text) eliminates Streamlit's default red controls without fragile CSS overrides.
- **D2 (`Show technical details` toggle, default off):** Keeps clinician view uncluttered while preserving full technical transparency (scores, `ce`/`sec` cutoffs, model/latency) for researchers and defense demos.
- **D3 (Soft teal user message tint):** Progressive CSS enhancement using `[data-testid="stChatMessage"]` for clearer visual turn separation; degrades gracefully if Streamlit changes test IDs.
- **D4 (Display-only citation highlighting):** Regex-based `:primary[...]` formatting highlights `(CPG p. X)` and `(India NCVBDC 2023, p. X)` on render while leaving stored response text untouched.

## 3. Files Modified / Added
- **Added:** `.streamlit/config.toml`
- **Modified:** `app.py` (UI layer only; `use_container_width` replaced with `width="stretch"`)
- **Added:** `docs/ui/STREAMLIT_UI_AUDIT.md`, `STREAMLIT_UI_DESIGN_SPEC.md`, `STREAMLIT_UI_IMPLEMENTATION_PLAN.md`, `STREAMLIT_UI_QA_CHECKLIST.md`, `STREAMLIT_UI_IMPLEMENTATION_REPORT.md`
- **Added:** 10 screenshots under `docs/ui/screenshots/` (4 `before_*`, 6 `after_*`)

## 4. Components Redesigned
1. Design tokens & scoped CSS (`app.py`, `.streamlit/config.toml`)
2. Application shell (`render_header()`, `render_notice()`)
3. Welcome screen & quick-prompt cards (`render_welcome()` inside `st.empty()` slot)
4. Conversation & composer (`show_message()`, `format_citations()`, concise `st.chat_input` placeholder)
5. Evidence display (`show_sources()` rewritten with native `st.badge` & `st.container`)
6. Sidebar (five grouped sections + `Show technical details` toggle)
7. Feedback states (`st.status`, `st.warning`, `st.info`, `st.error`, persisted `kind`)

## 5. Functional Preservation Results
- Verified via `git diff --name-only 617c585..HEAD`: **0 files modified** in `src/`, `data/`, or `runs/`.
- Preserved `build_rag()`, `get_index()`, `get_reranker_cached()`, `get_llm()`, `DenguideRAG.validate()`, `REFUSAL`, `QUICK_PROMPTS` exact questions, radio option values (`supporting_labeled`, `primary_required`), and privacy-safe `app.log` format.
- Fixed security audit finding **S1**: zero retrieved text or chunk metadata is interpolated into `unsafe_allow_html=True`.

## 6. Automated Test Results
- `uv run pytest -v`: **16 passed, 0 failed**.
- Streamlit `AppTest` verification across steps 1-7 + polish: empty load, quick-prompt clicks (`qp_0`, `qp_3`), history rerun persistence, refusal warning state, retrieval-only info state, and `show_tech` toggle OFF/ON behavior — all **0 exceptions**.

## 7. Responsive Verification Results
Browser-tested via Chrome DevTools across all four target viewports:
- Desktop (`1440x900`): centered 820px reading column, 2x2 quick-prompt grid, clean sidebar.
- Laptop (`1280x800`): proportional layout, zero clipping after increasing top padding to `3.5rem`.
- Tablet (`768x1024`): collapsible sidebar drawer, readable cards.
- Mobile (`390x844`): single-column stacked cards, readable sources, no horizontal overflow.

## 8. Accessibility Review
- Contrast targets WCAG AA across all primary, muted, and supporting text tokens.
- Added explicit `:focus-visible` outlines (`2px solid #0F766E`) for keyboard navigation.
- Source authority never relies on color alone: badges pair color with explicit text (`Primary` / `Supporting`) and distinct icons (`verified` / `info`), plus a text disclaimer on supporting sources.

## 9. Visual Evidence (`docs/ui/screenshots/`)
- **Before:** `before_desktop_welcome.png`, `before_desktop_answer.png`, `before_mobile_welcome.png`, `before_mobile_answer.png`
- **After:** `after_desktop_welcome.png`, `after_desktop_answer.png`, `after_laptop_welcome.png`, `after_tablet_welcome.png`, `after_mobile_welcome.png`, `after_mobile_answer.png`

## 10. Known Limitations
- **CPU-only local verification:** Live local LLM streaming (`Qwen3-8B`, `Gemma 4 26B-A4B`, `Llama 3.3 70B`) was not re-run in the browser on this CPU laptop; `get_llm()` and `st.write_stream()` were preserved unchanged and GPU generation was verified in Colab Run 16.
- **Browser-cached Dark Mode:** If a user previously selected Dark Mode in Streamlit's `Settings` menu, browser storage overrides `.streamlit/config.toml` until `Custom Theme` is selected.
- **Windows Python 3.12 exit warning:** `multiprocess.resource_tracker` prints a harmless `AttributeError` when stopping Streamlit with `Ctrl+C`; does not affect runtime.

## 11. Items for Project-Owner Decision
1. **Optional `.gitignore` cleanup:** `outputs/chroma_db_2docs/` and `outputs/chroma_db_multisource/` currently show as untracked in `git status`; adding `outputs/chroma_db_*/` to `.gitignore` would keep the working tree clean (left untouched as out-of-scope for UI).
2. **Branch policy:** All work remains on `modernize/denguide` and has not been merged to `main` per project policy.
