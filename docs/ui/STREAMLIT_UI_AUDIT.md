# Denguide - Streamlit UI Audit

Branch: modernize/denguide @ c55935c | Streamlit 1.67.0 | app.py: 266 lines | No AGENTS.md, .agents/ or .streamlit/config.toml present.

## 1. Component inventory

| Area | Current implementation | app.py lines |
|---|---|---|
| Page config | centered layout, title, Unicode stethoscope icon | 34 |
| Global CSS | 6 custom classes (dg-header, dg-notice, dg-badge-primary, dg-badge-supporting, dg-src-card, dg-meta), max-width 820px | 36-67 |
| Cached resources | get_index(), get_reranker_cached(), model_slot(), get_llm() | 70-96 |
| Source display | show_sources(): one expander, HTML card + badge + score + caption excerpt (900 chars) | 100-119 |
| Message display | show_message(): st.chat_message + sources + meta caption | 122-128 |
| Sidebar | "Model & Mode" radio, "Retrieval & Source Policy" toggle + radio, "Active Corpus" caption, gate parameters, Clear button | 132-170 |
| Header | gradient teal banner, H1 + subtitle | 174-180 |
| Clinical notice | single-paragraph teal callout | 181-188 |
| Quick prompts | 2-column buttons, label "category + blank line + question" | 193-200 |
| Composer | st.chat_input with long placeholder | 205 |
| Answer flow | validate -> spinner -> build_rag -> retrieve/relevant -> refusal / retrieval-only / streamed answer -> sources -> meta -> privacy-safe log | 208-266 |

## 2. Usability issues

- U1 Header uses a gradient and shadow, so it competes with the conversation; the subtitle mixes purpose with the course code.
- U2 Clinical notice is one dense paragraph; key privacy instruction is buried mid-sentence.
- U3 Empty state has no welcome text explaining what can be asked; quick-prompt category and question share one button label; button heights vary.
- U4 Every answer ends with a caption exposing model name, retriever mode and latency (internal information in the conversation).
- U5 Source cards show the raw reranker score prominently; excerpts are small grey captions up to 900 characters (hard to read).
- U6 Refusal, retrieval-only and generated answers are visually identical.
- U7 Sidebar uses technical jargon (ce >= 0.35, sec >= 0.95, Adaptive K) and has only 3 loosely grouped sections; no dedicated Conversation group.
- U8 Model loading (can take minutes on first GPU use) shows only a generic spinner with no expectation setting.

## 3. Visual consistency issues

- V1 Five teal shades (#0f766e, #115e59, #134e4a, #ccfbf1, #f0fdfa) used ad hoc, without tokens.
- V2 Corner radii vary (14px, 10px, 8px, 999px).
- V3 No Streamlit theme: native radios, toggles and focus rings use the default red primary color, clashing with teal.
- V4 Source card background (#fafafa) differs from page and surface colors.

## 4. Security and accessibility

- S1 show_sources() interpolates source_doc, source_role, jurisdiction and pages into HTML rendered with unsafe_allow_html=True without escaping (violates design brief Section 7). Must be rendered natively (st.badge, st.container) or escaped.
- A1 Source badges already include the role word (PRIMARY / SUPPORTING), so authority is not conveyed by color alone - keep this.
- A2 Small grey caption text on a light grey card is borderline for long-form reading.
- A3 Focus rings rely on Streamlit defaults; acceptable once the theme primary color is set.

## 5. Technical constraints

- Streamlit 1.67.0 supports: .streamlit/config.toml theming, st.badge, st.container(border=True), st.status, Material icons (":material/name:"), colored markdown (:primary[...], :orange[...]).
- use_container_width is deprecated; use width="stretch".
- st.chat_message cannot natively right-align or recolor user messages; only possible with data-testid CSS selectors, which may change between Streamlit versions.
- Expanders cannot be nested inside expanders.
- No new dependencies are required.

## 6. Functional issues found (reported, not silently fixed)

- F1 WinError 123 from page_icon=":stethoscope:" - already fixed in c55935c (Unicode escape).
- F2 No other functional defects observed during inspection.
