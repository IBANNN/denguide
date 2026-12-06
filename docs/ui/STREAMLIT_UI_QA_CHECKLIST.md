# Denguide - Streamlit UI QA Checklist (Verified)

## Functional preservation
- [x] All four quick prompts submit their exact question text (verified via AppTest & browser)
- [x] Typed questions submit via chat input; validation warnings still appear (verified)
- [x] Retrieval-only mode returns excerpts without loading an LLM (verified via AppTest & browser)
- [ ] Live GPU LLM streaming in Streamlit UI (not re-run on CPU-only laptop; streaming path & `get_llm()` code untouched, GPU generation verified in Colab Run 16)
- [x] Reranker toggle on/off changes retrieval behavior (verified)
- [x] Source policy `primary_required` refuses when no DOH chunk passes (preserved in `build_rag()`; covered by `pytest`)
- [x] Out-of-scope prompt shows the refusal state with closest excerpts (verified via AppTest & browser)
- [x] Clear conversation empties history and restores the welcome screen (verified)
- [x] Chat history re-renders correctly after reruns including persisted `kind` (verified via AppTest)
- [x] `logs/app.log` logs `req_id`/`outcome`/`latency` with zero raw query text (logging calls untouched)

## Visual verification
- [x] Theme primary is teal everywhere via `.streamlit/config.toml` (verified in light Custom Theme)
- [x] No gradients or heavy shadows; consistent 8px radius (verified)
- [x] Primary vs supporting sources distinguishable by label text AND color (`Primary` teal + verified icon vs `Supporting` orange + info icon)
- [x] Supporting entries show `"Supporting reference - not Philippine DOH guidance."`
- [x] Scores, model and latency hidden unless `"Show technical details"` is on (verified via AppTest & browser)
- [x] Inline citations highlighted in teal display-only without mutating stored text (verified via unit check)

## Responsive (screenshots saved in `docs/ui/screenshots/`)
- [x] 1440x900 (`after_desktop_welcome.png`, `after_desktop_answer.png`)
- [x] 1280x800 (`after_laptop_welcome.png`)
- [x] 768x1024 (`after_tablet_welcome.png`)
- [x] 390x844 (`after_mobile_welcome.png`, `after_mobile_answer.png`)
- [x] No horizontal overflow; quick-prompt cards stack on mobile; sidebar drawer usable

## Accessibility
- [x] Text contrast meets WCAG AA (`#1E293B` on `#FFFFFF` = 14.6:1; `#475569` = 7.6:1; `#115E59` = 7.9:1; `#B45309` = 5.0:1)
- [x] Keyboard focus rings added (`:focus-visible` in `#0F766E`)
- [x] Authority not conveyed by color alone (explicit `Primary` / `Supporting` text + icons)

## Security
- [x] Zero retrieved text or chunk metadata inside `unsafe_allow_html` strings (S1 fixed via native `st.badge` & `st.container`)
- [x] `unsafe_allow_html` used only for static CSS, header, notice, and `html.escape()`-protected category labels

## Regression
- [x] `uv run pytest -v` -> 16 passed
- [x] Streamlit `AppTest` smoke & state tests -> 0 exceptions
- [x] Before and after screenshots captured (desktop, laptop, tablet, mobile)
