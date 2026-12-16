"""
CPU-only checks of query understanding and the cloud app's retriever (no network).
The rewrite model is a stand-in, so these tests check the plumbing, not rewrite quality.

Run:  python -m pytest -q tests/test_query_understanding.py
"""
import numpy as np
import pytest

from src.cloud_rag import CloudDenguideRAG, load_cloud_store
from src.query_understanding import build_rewrite_messages, clean_rewrite, rewrite_question


class EchoLLM:
    """Returns a fixed reply, like a model stream."""
    def __init__(self, reply, family=None):
        self.reply, self.family, self.calls = reply, family, []

    def stream(self, messages, max_new_tokens=256):
        self.calls.append(messages)
        yield from [self.reply[:5], self.reply[5:]]


class BrokenLLM:
    def stream(self, messages, max_new_tokens=256):
        raise RuntimeError("Groq HTTP 429")


def test_clean_rewrite_strips_labels_quotes_and_think():
    assert clean_rewrite('Rewritten question: "Is ORS recommended for dengue?"\nextra') == "Is ORS recommended for dengue?"
    assert clean_rewrite("<think>plan</think>\nIs ORS recommended?") == "Is ORS recommended?"
    assert clean_rewrite("") is None
    assert clean_rewrite("x" * 400) is None


def test_rewrite_question_uses_history_and_no_think_for_qwen():
    llm = EchoLLM("Is ORS recommended for children with dengue?", family="qwen")
    out = rewrite_question(llm, "what about kids", history=["is ors ok for dengue"])
    assert out == "Is ORS recommended for children with dengue?"
    user = llm.calls[0][1]["content"]
    assert "is ors ok for dengue" in user and user.endswith("/no_think")


def test_rewrite_question_never_blocks_the_answer():
    assert rewrite_question(BrokenLLM(), "ors dengue?") is None
    assert rewrite_question(None, "ors dengue?") is None
    assert rewrite_question(EchoLLM("ors dengue?"), "ORS dengue?") is None   # same text: no second search


def test_build_rewrite_messages_keeps_last_three_earlier_questions():
    msgs = build_rewrite_messages("and for kids?", history=["a", "b", "c", "d"])
    assert "- a" not in msgs[1]["content"] and "- d" in msgs[1]["content"]


@pytest.fixture(scope="module")
def cloud_rag():
    chunks, vecs = load_cloud_store()
    return CloudDenguideRAG(chunks, vecs, token=None)      # no token: keyword search


def test_keyword_search_finds_messy_question_after_rewrite(cloud_rag):
    messy = "pwede ba ORS lang sa may probable dengue"
    rewritten = "Is oral rehydration solution alone enough for a patient with probable dengue?"
    hits = cloud_rag.retrieve(messy, search_query=rewritten)
    used = cloud_rag.relevant(hits)
    assert cloud_rag.last_mode == "keyword"
    assert 1 <= len(used) <= cloud_rag.context_k + cloud_rag.supporting_k
    assert any("71" in str(h["pages"]).split(",") for h in used)


def test_floor_blocks_unrelated_text(cloud_rag):
    assert cloud_rag.relevant(cloud_rag.retrieve("how do i bake banana bread")) == []


def test_dense_mode_fuses_dense_and_keyword_ranks(cloud_rag, monkeypatch):
    # Stand-in embedder: the query vector equals the ORS chunk on page 71, so dense and
    # keyword search agree, and the fused order must put that chunk first.
    target = next(i for i, c in enumerate(cloud_rag.chunks)
                  if str(c["pages"]) == "71" and "oral rehydration" in c["text"].lower())
    monkeypatch.setattr(cloud_rag, "_embed_query", lambda text: cloud_rag.embeddings[target])
    hits = cloud_rag.retrieve("Should ORS be given to patients with probable dengue?")
    assert cloud_rag.last_mode == "dense"
    assert hits[0]["chunk_id"] == cloud_rag.chunks[target]["chunk_id"]
    assert np.isclose(hits[0]["score"], 1.0, atol=1e-3)


class ScriptedLLM:
    """Replies by source: what it says when shown DOH pieces, and when shown India pieces."""
    def __init__(self, doh_reply, india_reply):
        self.doh_reply, self.india_reply, self.prompts = doh_reply, india_reply, []

    def stream(self, messages, max_new_tokens=256):
        user = messages[-1]["content"]
        self.prompts.append(user)
        reply = self.india_reply if "India text" in user else self.doh_reply
        for i in range(0, len(reply), 7):
            yield reply[i:i + 7]


DOH = {"chunk_id": "a", "text": "DOH text", "pages": "71", "source_doc": "Philippine DOH CPG 2023", "source_role": "primary"}
IND = {"chunk_id": "b", "text": "India text", "pages": "34", "source_doc": "India NCVBDC 2023", "source_role": "supporting"}


def test_doh_answer_never_sees_india_pieces(cloud_rag):
    cloud_rag.llm = ScriptedLLM("Yes, the CPG recommends ORS (CPG p. 71).", "unused")
    out = "".join(cloud_rag.stream_answer("ors?", [DOH, IND]))
    assert out == "Yes, the CPG recommends ORS (CPG p. 71)."
    assert len(cloud_rag.llm.prompts) == 1 and "India text" not in cloud_rag.llm.prompts[0]
    assert cloud_rag.last_used == [DOH]


def test_india_pieces_used_alone_when_doh_does_not_answer(cloud_rag):
    india = "Not covered by the Philippine DOH Dengue CPG (2023); supporting guidance from India NCVBDC (2023) states avoid NSAIDs (India NCVBDC 2023, p. 34)."
    cloud_rag.llm = ScriptedLLM("Not covered by the DOH Dengue CPG (2023).", india)
    out = "".join(cloud_rag.stream_answer("ibuprofen?", [DOH, IND]))
    assert out == india
    assert len(cloud_rag.llm.prompts) == 2 and "DOH text" not in cloud_rag.llm.prompts[1]
    assert cloud_rag.last_used == [IND]


def test_plain_refusal_when_no_pieces(cloud_rag):
    assert "".join(cloud_rag.stream_answer("bread?", [])) == "Not covered by the DOH Dengue CPG (2023)."


class WordReranker:
    """Stand-in cross-encoder: score = share of query words found in the piece."""
    def __init__(self):
        self.calls = 0

    def predict(self, pairs, batch_size=8):
        self.calls += 1
        out = []
        for q, text in pairs:
            words = [w for w in q.lower().split() if len(w) > 3]
            out.append(sum(w in text.lower() for w in words) / max(len(words), 1))
        return np.asarray(out, dtype=np.float32)


@pytest.fixture()
def reranked_rag():
    chunks, vecs = load_cloud_store()
    return CloudDenguideRAG(chunks, vecs, token=None, reranker=WordReranker())


def test_reranker_rescores_doh_and_india_candidates(reranked_rag):
    hits = reranked_rag.retrieve("oral rehydration solution probable dengue")
    assert all(h.get("reranked") for h in hits)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    n_doh = sum(h["source_role"] == "primary" for h in hits)
    assert n_doh == reranked_rag.candidate_k
    assert len(hits) - n_doh <= reranked_rag.supporting_candidates


def test_adaptive_k_keeps_one_or_two_per_source(reranked_rag):
    def hit(score, primary=True):
        return {"score": score, "reranked": True, "source_role": "primary" if primary else "supporting"}
    hits = [hit(0.99), hit(0.97), hit(0.96), hit(0.5, False), hit(0.2, False)]
    used = reranked_rag.relevant(hits)
    assert [h["score"] for h in used] == [0.99, 0.97, 0.5]          # second DOH piece only if >= 0.95
    assert reranked_rag.relevant([hit(0.99), hit(0.6)]) == [hit(0.99)]
    assert reranked_rag.relevant([hit(0.3), hit(0.1, False)]) == []  # nothing clears the 0.35 gate


def test_default_restates_every_question(reranked_rag, cloud_rag):
    from src.config import CONFIG
    assert CONFIG["rewrite_skip_score"] is None
    assert reranked_rag.needs_rewrite([{"score": 0.999, "reranked": True}])
    assert cloud_rag.needs_rewrite([{"score": 0.99}])


def test_threshold_mode_restates_only_when_the_best_doh_piece_is_unsure(reranked_rag, cloud_rag, monkeypatch):
    from src.config import CONFIG
    monkeypatch.setitem(CONFIG, "rewrite_skip_score", 0.95)
    sure = [{"score": 0.99, "reranked": True, "source_role": "primary"}]
    unsure = [{"score": 0.6, "reranked": True, "source_role": "primary"}]
    india_sure_doh_unsure = [{"score": 0.99, "reranked": True, "source_role": "supporting"},
                             {"score": 0.9, "reranked": True, "source_role": "primary"}]
    assert not reranked_rag.needs_rewrite(sure)
    assert reranked_rag.needs_rewrite(unsure)
    assert reranked_rag.needs_rewrite(india_sure_doh_unsure)   # DOH pieces decide
    assert cloud_rag.needs_rewrite([{"score": 0.99}])   # no reranker: no confidence signal, so rewrite


def test_refusal_variants_are_detected_but_labeled_india_answers_are_not():
    from src.cloud_rag import is_refusal_text
    assert is_refusal_text("Not covered by the DOH Dengue CPG (2023).")
    assert is_refusal_text("Not covered by the Philippine DOH Dengue CPG (2023).")
    assert not is_refusal_text("Not covered by the Philippine DOH Dengue CPG (2023); supporting guidance from "
                               "India NCVBDC (2023) states that fluids should be given (India NCVBDC 2023, p. 30).")
    assert not is_refusal_text("Yes, the CPG recommends ORS (CPG p. 71).")


def test_doh_refusal_variant_is_held_back_and_india_answers(cloud_rag):
    class VariantLLM:
        def stream(self, messages, max_new_tokens=256):
            user = messages[-1]["content"]
            reply = "Not covered by the India text answer." if "India text" in user else "Not covered by the Philippine DOH Dengue CPG (2023)."
            yield from [reply[:9], reply[9:30], reply[30:]]
    doh = {"chunk_id": "a", "text": "DOH text", "pages": "1", "source_id": "doh_cpg_2023", "source_doc": "DOH",
           "source_role": "primary", "jurisdiction": "PH", "score": 0.9}
    ind = dict(doh, chunk_id="b", text="India text", source_id="india_ncvbdc_2023", source_role="supporting")
    cloud_rag.llm = VariantLLM()
    out = "".join(cloud_rag.stream_answer("q", [doh, ind]))
    assert out == "Not covered by the India text answer."      # the DOH refusal is never shown twice
    assert cloud_rag.last_used == [ind]
