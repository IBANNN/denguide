# Denguide - Streamlit UI Design Specification

Design concept: Minimalist Clinical Utility. A focused clinical reference tool, not a generic chatbot.

## 1. Color tokens

| Token | Value | Use |
|---|---|---|
| primary | #115E59 | Wordmark, primary-source badge text |
| primary-accent | #0F766E | Interactive elements (theme primaryColor), citations |
| primary-tint | #F0FDFA | User message tint, primary badge background |
| background | #F8FAFC | App background |
| surface | #FFFFFF | Cards, notice, source entries |
| surface-alt | #F1F5F9 | Sidebar (theme secondaryBackgroundColor) |
| text | #1E293B | Headings and body (contrast 14.6:1 on white) |
| text-muted | #475569 | Captions and meta (7.6:1 on white; replaces #64748B for long text) |
| border | #E2E8F0 | Dividers and outlines |
| supporting | #B45309 | Supporting-source accent (5.0:1 on white) |

Theme file .streamlit/config.toml:
[theme] base="light", primaryColor="#0F766E", backgroundColor="#F8FAFC", secondaryBackgroundColor="#F1F5F9", textColor="#1E293B", font="sans serif".

## 2. Typography

System sans-serif (Streamlit "sans serif"). Wordmark 1.5rem/700. Welcome heading 1.3rem/650. Body 1rem, answer line-height 1.6. Meta and labels 0.82rem. Category labels 0.72rem uppercase, letter-spacing 0.04em.

## 3. Spacing, radius, elevation

Spacing scale 4 / 8 / 12 / 16 / 24 / 32 px. Radius 8px for all containers; badges use Streamlit native style. No shadows; 1px #E2E8F0 borders only. No gradients.

## 4. Component specifications

- C1 Header: compact, left-aligned, no banner. "Denguide" wordmark in primary + subtitle "Dengue clinical guideline lookup for Filipino primary care" + muted meta line "DOH CPG 2023 (primary) - India NCVBDC 2023 (supporting) - AI3 Group 11 research prototype". 1px bottom border.
- C2 Clinical notice: white surface, 1px border, 3px left accent in primary-accent, two short lines: purpose + clinical-judgment disclaimer, then bold privacy line "Do not enter patient names or personal identifiers." Static text only.
- C3 Welcome / quick prompts (empty chat only): heading "What would you like to look up?" + one line "Ask about diagnosis, warning signs, admission, fluids, or prevention - in English or Filipino/Taglish." Four equal bordered cards in a 2x2 grid (stack to one column on mobile). Each card: small uppercase category label + full-width button carrying the unchanged question text. Category labels and questions unchanged from QUICK_PROMPTS.
- C4 Conversation: native st.chat_message with Material avatars (user ":material/person:", assistant ":material/clinical_notes:"). User messages lightly tinted (primary-tint) via a scoped CSS selector (progressive enhancement; falls back to default if selector changes). Inline citations such as (CPG p. 26) and (India NCVBDC 2023, p. 12) are colored primary-accent on display only; stored answer text unchanged. No model/latency metadata unless technical details are enabled.
- C5 Sources: one collapsed expander per answer titled "Guideline sources (n)". Inside, numbered bordered entries: st.badge "Primary - Philippine DOH CPG 2023" (primary color, verified icon) or "Supporting - India NCVBDC 2023" (orange, info icon); meta line "Philippines - printed p. 26"; supporting entries add "Supporting reference - not Philippine DOH guidance."; excerpt trimmed to 600 characters at body size. Reranker score shown only when technical details are enabled. Refusal title: "Closest excerpts (not used - below relevance threshold or source policy)". All dynamic text rendered natively (no unsafe HTML).
- C6 Sidebar, five sections with consistent bold headings and one-line captions: (1) Answer model - existing radio values unchanged, hardware caption (GPU detected / CPU only, retrieval-only recommended); (2) Retrieval settings - reranker toggle + plain description, plus "Show technical details" toggle (default off); (3) Source policy - existing values unchanged, plain description; (4) Knowledge base - collection, primary doc (151 chunks), supporting doc (36 chunks), total 187; gate parameters only when technical details are on; (5) Conversation - Clear conversation (width stretch).
- C7 Composer: native st.chat_input, placeholder "Ask a dengue guideline question in English or Taglish..."; submission flow unchanged.

## 5. Interaction states

| State | Presentation |
|---|---|
| Empty chat | Welcome + quick-prompt cards |
| Retrieving | st.status "Searching the curated guidelines..." -> completes as "Found N relevant passage(s)" or "No passage met the relevance threshold" |
| Model loading | st.spinner "Loading <model> - the first load can take a few minutes..." |
| Streaming | st.write_stream inside the assistant message (unchanged) |
| Generated answer | Answer text + sources expander |
| Retrieval-only | st.info with retrieval-only explanation + sources |
| Refusal | st.warning with REFUSAL text (block icon) + closest excerpts |
| Validation error | st.warning (unchanged behavior) |
| Application error | st.error with existing message; never shows a fake answer |

## 6. Responsive behavior

Centered layout, max content width 820px, no fixed pixel widths. Columns stack natively below ~640px. Sidebar collapses to the native drawer on mobile. Verify at 1440x900, 1280x800, 768x1024, 390x844 with no horizontal overflow.
