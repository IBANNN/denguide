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

sys.path.insert(0, str(Path(__file__).resolve().parent))   # make `src` importable
from src.config import CONFIG, LOGS_DIR, ensure_dirs        # noqa: E402
from src.index import get_embed_model, load_or_build_2docs_index  # noqa: E402
from src.rag import DenguideRAG, REFUSAL, build_rag, get_reranker  # noqa: E402

ensure_dirs()
logging.basicConfig(filename=LOGS_DIR / "app.log", level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("denguide.app")

RETRIEVAL_ONLY = "Retrieval only (no LLM)"
EXAMPLES = [
    "Is the NS1 rapid diagnostic test recommended for suspected dengue?",
    "Should ORS be given to patients with probable dengue?",
    "Kailan dapat i-admit sa ospital ang pasyenteng may dengue?",
]

st.set_page_config(page_title="Denguide", page_icon="í¶Ÿ", layout="centered")


# ---------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading the 2-document guideline index (187 chunks)...")
def get_index():
    # BGE-M3 runs on CPU so the LLM has the whole GPU when generating.
    return load_or_build_2docs_index(get_embed_model(device="cpu"))


@st.cache_resource(show_spinner="Loading BGE-M3 cross-encoder reranker...")
def get_reranker_cached():
    return get_reranker()


@st.cache_resource
def model_slot():
    """Holds the one LLM kept on the GPU. Switching models unloads the old one first."""
    return {"name": None, "llm": None}


def get_llm(name):
    slot = model_slot()
    if slot["name"] != name:
        from src.llm import LocalLLM, free_gpu          # imported here so retrieval-only mode needs no GPU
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
    with st.expander(title):
        for h in hits:
            src = h.get("source_doc", "DOH CPG 2023")
            role = h.get("source_role", "primary").capitalize()
            juris = h.get("jurisdiction", "Philippines")
            pages = str(h.get("pages", "")).replace(",", ", ")
            st.markdown(f"**{src}** ({role} Â· {juris}) â€” **p. {pages}** Â· score `{h['score']:.2f}`")
            st.caption(h["text"][:1200] + ("..." if len(h["text"]) > 1200 else ""))


def show_message(msg):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            show_sources(msg.get("sources"), msg.get("sources_title", "Sources"))
            if msg.get("meta"):
                st.caption(msg["meta"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Answer model", list(CONFIG["llms"]) + [RETRIEVAL_ONLY])
    use_reranker = st.toggle(
        "Cross-encoder reranker (BGE-M3)",
        value=torch.cuda.is_available(),
        help="Uses candidate_k=10 + Adaptive K in [1,2] + cutoff 0.35. Turn off on CPU laptops for faster demo.",
    )
    source_policy = st.radio(
        "Supporting-source policy",
        ["supporting_labeled", "primary_required"],
        index=0,
        help="supporting_labeled: allow labeled India NCVBDC fallback; primary_required: refuse if no DOH CPG passage passes.",
    )
    if use_reranker:
        st.caption(
            f"Candidate K: {CONFIG['candidate_k']} Â· Adaptive K in [1, {CONFIG['top_k']}] Â· "
            f"gate: {CONFIG['reranker_cutoff']} Â· sec: {CONFIG['secondary_reranker_cutoff']}"
        )
    else:
        st.caption(f"Dense-only Top-k: {CONFIG['top_k']} Â· cosine cutoff: {CONFIG['sim_cutoff']}")
    st.caption(f"Active corpus: `{CONFIG['collection_2docs']}` (DOH CPG 2023 + India NCVBDC 2023)")
    if st.button("Clear chat"):
        st.session_state.messages = []
    with st.expander("Example questions"):
        for q in EXAMPLES:
            st.write("â€¢ " + q)

# ---------------------------------------------------------------- main page
st.title("í¶Ÿ Denguide")
st.caption("Guideline lookup for primary care providers Â· AI3 Group 11")
st.info(
    "Research prototype for health professionals. Answers are grounded on the 2023 Philippine DOH Dengue CPG "
    "(primary) and India NCVBDC 2023 (supporting) and do not replace clinical judgment. "
    "**Do not enter patient names or personal identifiers.**"
)

if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    show_message(m)

question = st.chat_input("Ask about dengue diagnosis, management or prevention")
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
        reply = {"role": "assistant", "content": "", "sources": [], "sources_title": "Sources"}
        try:
            with st.spinner("Searching the guidelines..."):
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
                reply["content"] = "Retrieval-only mode: the most relevant guideline excerpts are listed below."
                reply["sources"] = used
                st.markdown(reply["content"])
                outcome = "retrieval_only"
            else:
                with st.spinner(f"Loading {mode} (first time takes a few minutes)..."):
                    rag.llm = get_llm(mode)
                reply["content"] = st.write_stream(rag.stream_answer(question, used))
                reply["sources"] = used
                outcome = "answered"

            latency = time.perf_counter() - start
            reply["meta"] = f"{mode} Â· {'reranker' if use_reranker else 'dense'} Â· {latency:.1f} s"
            show_sources(reply["sources"], reply["sources_title"])
            st.caption(reply["meta"])
            # Privacy-safe structured logging (never persists raw user query text)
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
                                "If it keeps happening, switch to *Retrieval only* in the sidebar.")
            st.error(reply["content"])
        st.session_state.messages.append(reply)
