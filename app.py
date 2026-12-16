"""
Denguide web app (Streamlit).

Run from the project folder:   uv run streamlit run app.py
Uses the shared build_rag() factory and persistent versioned 2-Docs index (denguide_2docs_v1).
"""
import base64
import html
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import CONFIG, LOGS_DIR, ensure_dirs               # noqa: E402
from src.query_understanding import rewrite_question               # noqa: E402

try:
    import torch
    from src.index import get_embed_model, load_or_build_2docs_index   # noqa: E402
    from src.rag import DenguideRAG, REFUSAL, build_rag, get_reranker  # noqa: E402
    _LOCAL_ML_AVAILABLE = True
except ImportError:
    torch = None
    from src.cloud_rag import CloudDenguideRAG as DenguideRAG, REFUSAL  # noqa: E402
    _LOCAL_ML_AVAILABLE = False

CLOUD_MODE = (not _LOCAL_ML_AVAILABLE) or (os.environ.get("DENGUIDE_CLOUD_MODE") == "1")

def _get_secret(key):
    val = os.environ.get(key)
    if not val:
        try:
            val = st.secrets.get(key, "")
        except Exception:
            val = ""
    return val or ""

def _get_hf_token():
    return _get_secret("HF_TOKEN")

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

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ICON_PATH = ASSETS_DIR / "denguide_icon.png"
st.set_page_config(
    page_title="Denguide | Clinical Dengue Lookup",
    page_icon=str(ICON_PATH) if ICON_PATH.exists() else "\U0001FA7A",
    layout="centered",
)
if ICON_PATH.exists():
    st.logo(str(ICON_PATH), icon_image=str(ICON_PATH))

st.markdown(
    """
    <style>
      /* ===== Denguide design tokens ===== */
      :root {
        --dg-primary: var(--primary-color, #0F766E); --dg-accent: var(--primary-color, #0F766E);
        --dg-tint: rgba(15, 118, 110, 0.10);
        --dg-surface: var(--secondary-background-color, rgba(148, 163, 184, 0.08));
        --dg-text: var(--text-color, inherit);
        --dg-muted: color-mix(in srgb, var(--text-color, #475569) 68%, transparent);
        --dg-border: color-mix(in srgb, var(--text-color, #64748B) 18%, transparent);
        --dg-support: #D97706;
        --dg-radius: 8px;
      }
      /* ===== Layout ===== */
      .block-container { padding-top: 3.5rem; padding-bottom: 2.5rem; max-width: 820px; }
      /* ===== Header ===== */
      .dg-header { display: flex; align-items: center; gap: 0.85rem; padding: 0 0 0.75rem 0; border-bottom: 1px solid var(--dg-border); margin-bottom: 0.9rem; }
      .dg-header-icon { width: 46px; height: 46px; flex-shrink: 0; object-fit: contain; }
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
      [class*="st-key-qp_"] button { justify-content: flex-start; text-align: left; min-height: 2.8rem; border: none; background: transparent; padding: 0.15rem 0; }
      [class*="st-key-qp_"] button > div { width: 100%; text-align: left; }
      [class*="st-key-qp_"] button p { text-align: left; font-size: 0.92rem; line-height: 1.4; margin: 0; }
      [class*="st-key-qp_"] button:hover { background: transparent; color: var(--dg-accent); }
      /* ===== Conversation ===== */
      [data-testid="stChatMessage"] { border-radius: var(--dg-radius); }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--dg-tint); }
      [data-testid="stChatMessageContent"] p { line-height: 1.6; }
      [data-testid="stSidebar"] hr { margin: 0.6rem 0; }
      /* ===== Accessibility ===== */
      button:focus-visible, [role="radio"]:focus-visible, textarea:focus-visible { outline: 2px solid var(--dg-accent); outline-offset: 2px; }
      /* ===== Responsive ===== */
      @media (max-width: 640px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 2.75rem; }
        .dg-header h1 { font-size: 1.3rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the 2-document guideline index (187 chunks)...")
def get_index():
    if CLOUD_MODE:
        from src.cloud_rag import load_cloud_store
        return load_cloud_store()
    return load_or_build_2docs_index(get_embed_model(device="cpu"))


@st.cache_resource(show_spinner="Loading the cross-encoder reranker (first load downloads about 570 MB)...")
def get_reranker_cached():
    if CLOUD_MODE:
        from src.cloud_rag import OnnxReranker
        return OnnxReranker()
    return get_reranker()


@st.cache_resource
def model_slot():
    return {"name": None, "llm": None}


def get_llm(name):
    if GROQ_API_MODE:
        from src.hf_api_llm import GroqLLM
        return GroqLLM(name, api_key=_get_secret("GROQ_API_KEY"))
    if HF_API_MODE:
        from src.hf_api_llm import HFInferenceLLM
        return HFInferenceLLM(name, token=_get_hf_token())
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
def show_sources(hits, title, show_tech=False):
    """Numbered guideline evidence. Native Streamlit only (no raw HTML), so metadata and text are escaped."""
    if not hits:
        return
    with st.expander(f"{title} ({len(hits)})", expanded=False):
        for i, h in enumerate(hits, 1):
            primary = str(h.get("source_role", "primary")).lower() == "primary"
            src = str(h.get("source_doc", "DOH CPG 2023"))
            juris = str(h.get("jurisdiction", "Philippines"))
            pages = str(h.get("pages", "")).replace(",", ", ")
            page_lbl = "pp." if "," in pages else "p."
            with st.container(border=True):
                st.badge(
                    f"{i}. {'Primary' if primary else 'Supporting'} · {src}",
                    icon=":material/verified:" if primary else ":material/info:",
                    color="primary" if primary else "orange",
                )
                meta = f"{juris} · printed {page_lbl} {pages}"
                if show_tech and h.get("score") is not None:
                    meta += f" · rerank/similarity score {float(h['score']):.2f}"
                st.caption(meta)
                if not primary:
                    st.caption("Supporting reference — not Philippine DOH guidance.")
                text = str(h.get("text", ""))
                st.markdown(text[:600] + ("..." if len(text) > 600 else ""))


USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = str(ICON_PATH) if ICON_PATH.exists() else ":material/medical_services:"
CITATION_RE = re.compile(r"\((?:CPG|India NCVBDC 2023)[^()]*?pp?\.\s*[^()]+\)")


def format_citations(text):
    """Display-only: color inline guideline citations teal. Stored answer text is unchanged."""
    return CITATION_RE.sub(lambda m: f":primary[{m.group(0)}]", text or "")


def show_message(msg, show_tech=False):
    avatar = ASSISTANT_AVATAR if msg["role"] == "assistant" else USER_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        kind = msg.get("kind", "answer") if msg["role"] == "assistant" else "user"
        if kind == "refusal":
            st.warning(msg["content"], icon=":material/block:")
        elif kind == "retrieval_only":
            st.info(msg["content"], icon=":material/manage_search:")
        elif kind == "error":
            st.error(msg["content"], icon=":material/error:")
        elif kind == "answer":
            st.markdown(format_citations(msg["content"]))
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("understood_as"):
                st.caption(f"Understood as: *{msg['understood_as']}*")
            show_sources(msg.get("sources"), msg.get("sources_title", "Guideline sources"), show_tech)
            if show_tech and msg.get("meta"):
                st.caption(msg["meta"])


# ---------------------------------------------------------------- sidebar
GPU_AVAILABLE = bool(torch is not None and torch.cuda.is_available())
GROQ_API_MODE = (not GPU_AVAILABLE) and bool(_get_secret("GROQ_API_KEY"))
HF_API_MODE = (not GPU_AVAILABLE) and (not GROQ_API_MODE) and bool(_get_hf_token())
CLOUD_LLM_MODE = GROQ_API_MODE or HF_API_MODE


def sidebar_section(title, caption=None):
    st.markdown(f"**{title}**")
    if caption:
        st.caption(caption)


with st.sidebar:
    sidebar_section(
        "Answer model",
        "GPU detected: local LLM answers available." if GPU_AVAILABLE
        else ("Cloud LLM active via Groq Free API." if GROQ_API_MODE
              else ("Cloud LLM active via HF Inference API." if HF_API_MODE
                    else "CPU only: retrieval-only mode recommended.")),
    )
    mode = st.radio(
        "Answer generator",
        [RETRIEVAL_ONLY] + list(CONFIG["llms"]),
        index=(3 if GROQ_API_MODE else (1 if (GPU_AVAILABLE or HF_API_MODE) else 0)),
        label_visibility="collapsed",
        help="Use Retrieval only on CPU laptops for instant demo; select an LLM on GPU.",
    )

    st.divider()
    sidebar_section("Retrieval settings")
    if CLOUD_MODE:
        use_reranker = st.toggle(
            "Cross-encoder reranker (bge-reranker-v2-m3)",
            value=True,
            help="Stage 1 search -> reranker + Adaptive K in [1,2], as in Run 16. Runs on CPU (int8).",
        )
        st.caption("Re-scores the top candidates and keeps only the 1-2 most relevant passages per source.")
    else:
        use_reranker = st.toggle(
            "Cross-encoder reranker (BGE-M3)",
            value=GPU_AVAILABLE,
            help="Stage 1 top-10 -> BGE-M3 reranker + Adaptive K in [1,2].",
        )
        st.caption("Re-scores the top candidates and keeps only the 1-2 most relevant passages.")
    show_tech = st.toggle(
        "Show technical details",
        value=False,
        key="show_tech",
        help="Show similarity scores, retrieval gate parameters, model name and latency.",
    )

    st.divider()
    sidebar_section("Source policy")
    source_policy = st.radio(
        "Supporting-source policy",
        ["supporting_labeled", "primary_required"],
        index=0,
        format_func=lambda x: "Labeled supporting fallback" if x == "supporting_labeled" else "DOH primary required (strict)",
        label_visibility="collapsed",
        help="Labeled fallback surfaces India NCVBDC with a clear disclaimer; strict mode refuses if no DOH CPG chunk passes.",
    )
    st.caption(
        "Labeled fallback may use India NCVBDC when the DOH CPG has no match, with a disclaimer. "
        "Strict mode answers only from the DOH CPG."
    )

    st.divider()
    sidebar_section("Knowledge base")
    st.caption(
        f"Collection: `{CONFIG['collection_2docs']}` · 187 chunks\n\n"
        "- **Primary:** Philippine DOH Dengue CPG (May 2023) · 151 chunks\n"
        "- **Supporting:** India NCVBDC Dengue Guidelines (2023) · 36 chunks"
    )
    if show_tech:
        if use_reranker:
            st.caption(f"Gate: `ce >= {CONFIG['reranker_cutoff']}` · Adaptive K `[1, {CONFIG['top_k']}]` (`sec >= {CONFIG['secondary_reranker_cutoff']}`)")
        else:
            st.caption(f"Dense-only: Top-{CONFIG['top_k']} · cosine `>= {CONFIG['sim_cutoff']}`")

    st.divider()
    sidebar_section("Conversation")
    if st.button("Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------- main page
def _icon_data_uri():
    if not ICON_PATH.exists():
        return ""
    b64 = base64.b64encode(ICON_PATH.read_bytes()).decode("ascii")
    return f"<img class='dg-header-icon' src='data:image/png;base64,{b64}' alt='Denguide logo' />"


def render_header():
    st.markdown(
        f"<div class='dg-header'>"
        f"{_icon_data_uri()}"
        f"<div><h1>Denguide</h1>"
        f"<p>Dengue clinical guideline lookup for Filipino primary care</p>"
        f"<div class='dg-meta-line'>Philippine DOH CPG 2023 (primary) &middot; "
        f"India NCVBDC 2023 (supporting) &middot; AI3 Group 11 research prototype</div>"
        f"</div></div>",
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


welcome_slot = st.empty()
queued_prompt = None
if not st.session_state.messages:
    with welcome_slot.container():
        queued_prompt = render_welcome()

for m in st.session_state.messages:
    show_message(m, show_tech)

typed_question = st.chat_input("Ask a dengue guideline question in English or Taglish...")
question = queued_prompt or typed_question

if question is not None:
    problem = DenguideRAG.validate(question)
    if problem:
        st.warning(problem)
        st.stop()

    welcome_slot.empty()
    req_id = uuid.uuid4().hex[:8]
    user_msg = {"role": "user", "content": question}
    st.session_state.messages.append(user_msg)
    show_message(user_msg)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        start = time.perf_counter()
        reply = {"role": "assistant", "content": "", "sources": [], "sources_title": "Guideline sources"}
        try:
            with st.status("Searching the curated guidelines...", expanded=False) as status:
                if CLOUD_MODE:
                    from src.cloud_rag import CloudDenguideRAG
                    _chunks, _vecs = get_index()
                    rag = CloudDenguideRAG(
                        chunks=_chunks, embeddings=_vecs,
                        token=_get_hf_token(), source_policy=source_policy,
                        reranker=get_reranker_cached() if use_reranker else None,
                    )
                else:
                    rag = build_rag(
                        index=get_index(),
                        use_reranker=use_reranker,
                        reranker=get_reranker_cached() if use_reranker else None,
                        source_policy=source_policy,
                    )
                # Query understanding: the answer model restates a messy question (typos, jumbled
                # order, Taglish, follow-ups) in clinical English, then one search runs with both
                # wordings. With rewrite_skip_score set, a first search decides whether to restate.
                hits, search_query = None, None
                restate = mode != RETRIEVAL_ONLY and CONFIG.get("query_rewrite", True)
                if restate and CONFIG.get("rewrite_skip_score") is not None and hasattr(rag, "needs_rewrite"):
                    hits = rag.retrieve(question)
                    restate = rag.needs_rewrite(hits)
                if restate:
                    status.update(label="Understanding the question...")
                    rag.llm = get_llm(mode)
                    earlier = [m["content"] for m in st.session_state.messages[:-1] if m.get("role") == "user"]
                    search_query = rewrite_question(rag.llm, question, history=earlier)
                    if search_query:
                        status.update(label="Searching with the restated question...")
                if hits is None or search_query:
                    hits = rag.retrieve(question, search_query=search_query)
                used = rag.relevant(hits)
                mode_note = " (keyword search)" if getattr(rag, "last_mode", None) == "keyword" else ""
                status.update(
                    label=(f"Found {len(used)} relevant passage(s){mode_note}" if used
                           else f"No passage met the relevance threshold{mode_note}"),
                    state="complete",
                )
            if search_query:
                st.caption(f"Understood as: *{search_query}*")
                reply["understood_as"] = search_query

            if not used:
                reply["content"] = REFUSAL
                reply.update(sources=hits[:2], sources_title="Closest excerpts (not used — below relevance threshold or source policy)")
                reply["kind"] = "refusal"
                st.warning(REFUSAL, icon=":material/block:")
                outcome = "refused"
            elif mode == RETRIEVAL_ONLY:
                reply["content"] = "Retrieval-only mode: the most relevant guideline excerpts are shown below. Select an answer model in the sidebar for a written answer."
                reply["sources"] = used
                reply["kind"] = "retrieval_only"
                st.info(reply["content"], icon=":material/manage_search:")
                outcome = "retrieval_only"
            else:
                if rag.llm is None:
                    with st.spinner(f"Connecting to {mode}..." if CLOUD_LLM_MODE else f"Loading {mode} — the first load can take a few minutes..."):
                        rag.llm = get_llm(mode)
                reply["content"] = st.write_stream(rag.stream_answer(question, used))
                reply["sources"] = getattr(rag, "last_used", None) or used   # pieces behind this answer
                reply["kind"] = "answer"
                outcome = "answered"

            latency = time.perf_counter() - start
            reply["meta"] = f"{mode} · {'BGE-M3 Reranker' if use_reranker else 'Dense-only'} · {latency:.2f} s"
            show_sources(reply["sources"], reply["sources_title"], show_tech)
            if show_tech:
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
                                "If it keeps happening, try another model or switch to *Retrieval only (no LLM)* in the sidebar.")
            print(f"[denguide] req_id={req_id} mode={mode} error={type(exc).__name__}: {str(exc)[:180]}", file=sys.stderr, flush=True)
            reply["kind"] = "error"
            st.error(reply["content"], icon=":material/error:")
            if show_tech:
                st.caption(f"Technical error: {type(exc).__name__}: {str(exc)[:180]}")
        st.session_state.messages.append(reply)
