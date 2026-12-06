# Denguide - Streamlit UI QA Checklist

## Functional preservation
- [ ] All four quick prompts submit their exact question text
- [ ] Typed questions submit via chat input; validation warnings still appear
- [ ] Retrieval-only mode returns excerpts without loading an LLM
- [ ] Each LLM option loads, streams and stores the answer (GPU)
- [ ] Reranker toggle on/off changes retrieval behavior
- [ ] Source policy primary_required refuses when no DOH chunk passes
- [ ] Out-of-scope prompt shows the refusal state with closest excerpts
- [ ] Clear conversation empties history and restores the welcome screen
- [ ] Chat history re-renders correctly after reruns (including old messages without "kind")
- [ ] logs/app.log contains req_id/outcome/latency and no raw question text

## Visual verification
- [ ] Theme primary is teal everywhere (no default red)
- [ ] No gradients or heavy shadows; consistent 8px radius
- [ ] Primary vs supporting sources distinguishable by label text AND color
- [ ] Supporting entries show the "not Philippine DOH guidance" line
- [ ] Scores, model and latency hidden unless "Show technical details" is on
- [ ] Inline citations visibly highlighted

## Responsive (capture screenshots in docs/ui/screenshots/)
- [ ] 1440x900  - [ ] 1280x800  - [ ] 768x1024  - [ ] 390x844
- [ ] No horizontal overflow; quick-prompt cards stack on mobile; sidebar drawer usable

## Accessibility
- [ ] Text contrast meets WCAG AA (body >= 4.5:1)
- [ ] All controls reachable with Tab; focus ring visible
- [ ] Authority not conveyed by color alone

## Security
- [ ] No retrieved text or chunk metadata inside unsafe_allow_html strings
- [ ] unsafe_allow_html used only for static CSS/header/notice markup

## Regression
- [ ] uv run pytest -v -> 16 passed
- [ ] Streamlit AppTest smoke test -> zero exceptions
- [ ] Before and after screenshots captured (desktop + mobile)
