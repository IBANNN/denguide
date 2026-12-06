"""
Denguide web app (Streamlit).

Run from the project folder:   uv run streamlit run app.py
Uses the shared build_rag() factory and persistent versioned 2-Docs index (denguide_2docs_v1).
"""
import logging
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

st.set_page_config(page_title="Denguide | Clinical Dengue Lookup", page_icon=":stethoscope:", layout="centered")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 820px; }
      .dg-header {
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
        color: #ffffff; padding: 1.25rem 1.5rem; border-radius: 14px;
        margin-bottom: 0.9rem; box-shadow: 0 4px 14px rgba(15, 118, 110, 0.16);
      }
      .dg-header h1 { margin: 0; font-size: 1.65rem; font-weight: 700; color: #ffffff; }
      .dg-header p { margin: 0.25rem 0 0 0; font-size: 0.92rem; color: #ccfbf1; }
      .dg-notice {
        background: #f0fdfa; border-left: 4px solid #0f766e; color: #134e4a;
        padding: 0.65rem 0.95rem; border-radius: 8px; font-size: 0.86rem; margin-bottom: 1rem;
      }
      .dg-badge-primary {
        display: inline-block; background: #ccfbf1; color: #115e59;
        font-weight: 600; font-size: 0.76rem; padding: 0.15rem 0.5rem; border-radius: 999px;
      }
      .dg-badge-supporting {
        display: inline-block; background: #fef3c7; color: #92400e;
        font-weight: 600; font-size: 0.76rem; padding: 0.15rem 0.5rem; border-radius: 999px;
      }
      .dg-src-card {
        border: 1px solid #e2e8f0; border-radius: 10px; padding: 0.75rem 0.9rem;
        margin-bottom: 0.6rem; background: #fafafa;
      }
      .dg-meta { font-size: 0.8rem; color: #64748b; margin-top: 0.25rem; }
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


def show_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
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
st.markdown(
    "<div class='dg-header'>"
    "<h1>Denguide</h1>"
    "<p>Primary-Care Dengue Clinical Practice Guideline Assistant &middot; AI3 Group 11</p>"
    "</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='dg-notice'>"
    "<b>Research prototype for health professionals.</b> Grounded on the Philippine DOH Dengue CPG (May 2023, primary) "
    "and India NCVBDC (2023, supporting). Does not replace clinical judgment. "
    "<b>Do not enter patient names or personal identifiers.</b>"
    "</div>",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []

queued_prompt = None
if not st.session_state.messages:
    st.markdown("##### Try an example clinical question")
    cols = st.columns(2)
    for idx, (tag, qtext) in enumerate(QUICK_PROMPTS):
        with cols[idx % 2]:
            if st.button(f"{tag}\n\n{qtext}", key=f"qp_{idx}", use_container_width=True):
                queued_prompt = qtext

for m in st.session_state.messages:
    show_message(m)

typed_question = st.chat_input("Ask in English or Filipino/Taglish about dengue diagnosis, admission, fluids, or prevention...")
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

    with st.chat_message("assistant"):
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
