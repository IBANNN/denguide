"""
Denguide web app (Streamlit).

Run from the project folder:   uv run streamlit run app.py
Uses the shared build_rag() factory and persistent versioned 2-Docs index (denguide_2docs_v1).
"""
import html
import logging
import re
import sys
import time
import uuid
from pathlib import Path

import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import CONFIG, LOGS_DIR, ensure_dirs               # noqa: E402
from src.index import get_embed_model, load_or_build_2docs_index   # noqa: E402
from src.rag import DenguideRAG, REFUSAL, build_rag, get_reranker  # noqa: E402

ensure_dirs()
logging.basicConfig(filename=LOGS_DIR / "app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("denguide.app")

RETRIEVAL_ONLY = "Retrieval only (no LLM)"
QUICK_PROMPTS = [
    ("English · DOH Primary", "Is the NS1 rapid diagnostic test recommended for suspected dengue?"),
    ("Taglish · Admission", "Kailan dapat i-admit sa ospital ang pasyenteng may dengue?"),
    ("Supporting · NCVBDC", "What is the incubation period of dengue virus?"),
    ("Out-of-Scope Test", "What is the dosage of metformin for type 2 diabetes?"),
]

st.set_page_config(page_title="Denguide | Clinical Dengue Lookup", page_icon="\U0001FA7A", layout="centered")

st.markdown(
    """
    <style>
      /* ===== Denguide design tokens ===== */
      :root {
        --dg-primary: #115E59; --dg-accent: #0F766E; --dg-tint: #F0FDFA;
        --dg-surface: #FFFFFF; --dg-text: #1E293B; --dg-muted: #475569;
        --dg-border: #E2E8F0; --dg-support: #B45309; --dg-support-tint: #FFFBEB;
        --dg-radius: 8px;
      }
      /* ===== Layout ===== */
      .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 820px; }
      /* ===== Header ===== */
      .dg-header { padding: 0 0 0.75rem 0; border-bottom: 1px solid var(--dg-border); margin-bottom: 0.9rem; }
      .dg-header h1 { margin: 0; padding: 0; font-size: 1.5rem; font-weight: 700; color: var(--dg-primary); letter-spacing: -0.01em; }
      .dg-header p { margin: 0.15rem 0 0 0; font-size: 0.95rem; color: var(--dg-text); }
      .dg-header .dg-meta-line { font-size: 0.82rem; color: var(--dg-muted); margin-top: 0.2rem; }
      .dg-header h1 a, .dg-header [data-testid="stHeaderActionElements"] { display: none; }
      /* ===== Clinical notice ===== */
      .dg-notice {
        background: var(--dg-surface); border: 1px solid var(--dg-border); border-left: 3px solid var(--dg-accent);
        border-radius: var(--dg-radius); padding: 0.6rem 0.9rem; font-size: 0.86rem; line-height: 1.5;
        color: var(--dg-text); margin-bottom: 1.1rem;
      }
      .dg-notice b, .dg-notice strong { color: var(--dg-primary); }
      /* ===== Welcome and quick prompts ===== */
      .dg-welcome h3 { font-size: 1.3rem; font-weight: 650; margin: 0.4rem 0 0.2rem 0; color: var(--dg-text); }
      .dg-welcome p { font-size: 0.92rem; color: var(--dg-muted); margin: 0 0 0.8rem 0; }
      .dg-cat { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--dg-muted); margin-bottom: 0.35rem; }
      .dg-cat-support { color: var(--dg-support); }
      .dg-welcome h3 a, .dg-welcome [data-testid="stHeaderActionElements"] { display: none; }
      [class*="st-key-qp_"] button { justify-content: flex-start; text-align: left; min-height: 3.4rem; border-color: var(--dg-border); }
      [class*="st-key-qp_"] button p { text-align: left; font-size: 0.92rem; line-height: 1.4; }
      [class*="st-key-qp_"] button:hover { border-color: var(--dg-accent); color: var(--dg-primary); }
      /* ===== Conversation ===== */
      [data-testid="stChatMessage"] { border-radius: var(--dg-radius); }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--dg-tint); }
      [data-testid="stChatMessageContent"] p { line-height: 1.6; }
      /* ===== Legacy source styles (replaced in sources step) ===== */
      .dg-badge-primary { display: inline-block; background: var(--dg-tint); color: var(--dg-primary); font-weight: 600; font-size: 0.76rem; padding: 0.15rem 0.5rem; border-radius: 6px; }
      .dg-badge-supporting { display: inline-block; background: var(--dg-support-tint); color: var(--dg-support); font-weight: 600; font-size: 0.76rem; padding: 0.15rem 0.5rem; border-radius: 6px; }
      .dg-src-card { border: 1px solid var(--dg-border); border-radius: var(--dg-radius); padding: 0.75rem 0.9rem; margin-bottom: 0.6rem; background: var(--dg-surface); }
      .dg-meta { font-size: 0.8rem; color: var(--dg-muted); margin-top: 0.25rem; }
      /* ===== Accessibility ===== */
      button:focus-visible, [role="radio"]:focus-visible, textarea:focus-visible { outline: 2px solid var(--dg-accent); outline-offset: 2px; }
      /* ===== Responsive ===== */
      @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
        .dg-header h1 { font-size: 1.3rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the 2-document guideline index (187 chunks)...")
def get_index():
    return load_or_build_2docs_index(get_embed_model(device="cpu"))


@st.cache_resource(show_spinner="Loading BGE-M3 cross-encoder reranker...")
def get_reranker_cached():
    return get_reranker()


@st.cache_resource
def model_slot():
    return {"name": None, "llm": None}


def get_llm(name):
    slot = model_slot()
    if slot["name"] != name:
        from src.llm import LocalLLM, free_gpu
        if slot["llm"] is not None:
            slot["llm"].unload()
            slot.update(name=None, llm=None)
            free_gpu()
        slot["llm"] = LocalLLM(name)
        slot["name"] = name
    return slot["llm"]


# ---------------------------------------------------------------- display helpers
def show_sources(hits, title):
    if not hits:
        return
    with st.expander(f"{title} ({len(hits)})", expanded=False):
        for h in hits:
            src = h.get("source_doc", "DOH CPG 2023")
            role = h.get("source_role", "primary").lower()
            juris = h.get("jurisdiction", "Philippines")
            pages = str(h.get("pages", "")).replace(",", ", ")
            badge_cls = "dg-badge-primary" if role == "primary" else "dg-badge-supporting"
            badge_lbl = f"{role.upper()} · {src}"
            snippet = h["text"][:900] + ("..." if len(h["text"]) > 900 else "")
            st.markdown(
                f"<div class='dg-src-card'>"
                f"<span class='{badge_cls}'>{badge_lbl}</span> "
                f"<span class='dg-meta'>&nbsp;{juris} &middot; <b>p. {pages}</b> &middot; score {h['score']:.2f}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
            st.caption(snippet)


ASSISTANT_AVATAR = ":material/medical_services:"
CITATION_RE = re.compile(r"\((?:CPG|India NCVBDC 2023)[^()]*?pp?\.\s*[^()]+\)")


def format_citations(text):
    """Display-only: color inline guideline citations teal. Stored answer text is unchanged."""
    return CITATION_RE.sub(lambda m: f":primary[{m.group(0)}]", text or "")


def show_message(msg):
    avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else None
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(format_citations(msg["content"]) if msg["role"] == "assistant" else msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("sources"), msg.get("sources_title", "Retrieved Sources"))
            if msg.get("meta"):
                st.caption(msg["meta"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.subheader("Model & Mode")
    mode = st.radio(
        "Answer generator",
        [RETRIEVAL_ONLY] + list(CONFIG["llms"]),
        index=0 if not torch.cuda.is_available() else 1,
        help="Use Retrieval only on CPU laptops for instant demo; select an LLM on GPU.",
    )

    st.divider()
    st.subheader("Retrieval & Source Policy")
    use_reranker = st.toggle(
        "Cross-encoder reranker (BGE-M3)",
        value=torch.cuda.is_available(),
        help="Stage 1 top-10 -> BGE-M3 reranker + Adaptive K in [1,2].",
    )
    source_policy = st.radio(
        "Supporting-source policy",
        ["supporting_labeled", "primary_required"],
        index=0,
        format_func=lambda x: "Labeled supporting fallback" if x == "supporting_labeled" else "DOH primary required (strict)",
        help="Labeled fallback surfaces India NCVBDC with a clear disclaimer; strict mode refuses if no DOH CPG chunk passes.",
    )

    st.divider()
    st.subheader("Active Corpus")
    st.caption(
        f"Collection: `{CONFIG['collection_2docs']}` (187 chunks)\n\n"
        f"- **Primary:** Philippine DOH CPG (May 2023, 151 chunks)\n"
        f"- **Supporting:** India NCVBDC (2023, 36 chunks)"
    )
    if use_reranker:
        st.caption(f"Gate: `ce >= {CONFIG['reranker_cutoff']}` · Adaptive K `[1, {CONFIG['top_k']}]` (`sec >= {CONFIG['secondary_reranker_cutoff']}`)")
    else:
        st.caption(f"Dense-only: Top-{CONFIG['top_k']} · cosine `>= {CONFIG['sim_cutoff']}`")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------- main page
def render_header():
    st.markdown(
        "<div class='dg-header'>"
        "<h1>Denguide</h1>"
        "<p>Dengue clinical guideline lookup for Filipino primary care</p>"
        "<div class='dg-meta-line'>Philippine DOH CPG 2023 (primary) &middot; "
        "India NCVBDC 2023 (supporting) &middot; AI3 Group 11 research prototype</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_notice():
    st.markdown(
        "<div class='dg-notice' role='note'>"
        "<b>Research prototype for health professionals.</b> Answers are drawn only from the "
        "curated dengue guidelines and do not replace clinical judgment.<br>"
        "<strong>Do not enter patient names or personal identifiers.</strong>"
        "</div>",
        unsafe_allow_html=True,
    )


render_header()
render_notice()

if "messages" not in st.session_state:
    st.session_state.messages = []

def render_welcome():
    """Empty-chat welcome with four labeled quick-prompt cards. Returns the selected question or None."""
    st.markdown(
        "<div class='dg-welcome'><h3>What would you like to look up?</h3>"
        "<p>Ask about diagnosis, warning signs, admission, fluids, or prevention "
        "&mdash; in English or Filipino/Taglish. Or start with an example:</p></div>",
        unsafe_allow_html=True,
    )
    selected = None
    cols = st.columns(2, gap="small")
    for idx, (tag, qtext) in enumerate(QUICK_PROMPTS):
        cat_cls = "dg-cat dg-cat-support" if tag.startswith("Supporting") else "dg-cat"
        with cols[idx % 2]:
            with st.container(border=True):
                st.markdown(f"<div class='{cat_cls}'>{html.escape(tag)}</div>", unsafe_allow_html=True)
                if st.button(qtext, key=f"qp_{idx}", width="stretch"):
                    selected = qtext
    return selected


queued_prompt = render_welcome() if not st.session_state.messages else None

for m in st.session_state.messages:
    show_message(m)

typed_question = st.chat_input("Ask a dengue guideline question in English or Taglish...")
question = queued_prompt or typed_question

if question is not None:
    problem = DenguideRAG.validate(question)
    if problem:
        st.warning(problem)
        st.stop()

    req_id = uuid.uuid4().hex[:8]
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    show_message(user_msg)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        start = time.perf_counter()
        reply = {"role": "assistant", "content": "", "sources": [], "sources_title": "Retrieved Sources"}
        try:
            with st.spinner("Searching curated dengue guidelines..."):
                rag = build_rag(
                    index=get_index(),
                    use_reranker=use_reranker,
                    reranker=get_reranker_cached() if use_reranker else None,
                    source_policy=source_policy,
                )
                hits = rag.retrieve(question)
                used = rag.relevant(hits)

            if not used:
                reply["content"] = REFUSAL
                reply.update(sources=hits[:2], sources_title="Closest excerpts (below cutoff / policy)")
                st.markdown(REFUSAL)
                outcome = "refused"
            elif mode == RETRIEVAL_ONLY:
                reply["content"] = "Retrieval-only mode: the most relevant guideline excerpts are shown below."
                reply["sources"] = used
                st.markdown(reply["content"])
                outcome = "retrieval_only"
            else:
                with st.spinner(f"Loading {mode}..."):
                    rag.llm = get_llm(mode)
                reply["content"] = st.write_stream(rag.stream_answer(question, used))
                reply["sources"] = used
                outcome = "answered"

            latency = time.perf_counter() - start
            reply["meta"] = f"{mode} · {'BGE-M3 Reranker' if use_reranker else 'Dense-only'} · {latency:.2f} s"
            show_sources(reply["sources"], reply["sources_title"])
            st.caption(reply["meta"])
            log.info(
                "req_id=%s corpus=%s mode=%s reranker=%s policy=%s outcome=%s latency=%.2f",
                req_id, CONFIG["collection_2docs"], mode, use_reranker, source_policy, outcome, latency,
            )
        except Exception as exc:
            log.error(
                "req_id=%s corpus=%s mode=%s reranker=%s error_type=%s",
                req_id, CONFIG["collection_2docs"], mode, use_reranker, type(exc).__name__,
            )
            reply["content"] = ("Sorry, something went wrong while answering. Please try again. "
                                "If it keeps happening, switch to *Retrieval only (no LLM)* in the sidebar.")
            st.error(reply["content"])
        st.session_state.messages.append(reply)
