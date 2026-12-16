"""CPU-only checks of the Run 18 pipeline (src/rag_run18.py) with stand-in retriever, reranker and translator."""
from types import SimpleNamespace

import pytest

from src.rag import REFUSAL
from src.rag_run18 import (
    RUN18_SETTINGS, SYSTEM_PROMPT_V4, Run18RAG, build_messages_v4, is_filipino, is_refusal_v4,
)


class FakeNode:
    def __init__(self, nid, text, pages, source_doc="DOH CPG 2023"):
        self.node_id, self._text = nid, text
        self.metadata = {"pages": pages, "source_doc": source_doc}

    def get_content(self):
        return self._text


CORPUS = {
    "admit": FakeNode("c_admit", "admission criteria vomiting mucosal bleeding", "52"),
    "ns1": FakeNode("c_ns1", "NS1 rapid diagnostic test recommended", "26"),
    "india": FakeNode("c_ind", "paracetamol 10 mg/kg avoid NSAIDs", "34", "India NCVBDC 2023"),
}


class FakeRetriever:
    """English queries find the admission chunk; Taglish queries only find noise."""
    def retrieve(self, q):
        if "admitted" in q or "admission" in q:
            return [SimpleNamespace(node=CORPUS["admit"], score=0.9), SimpleNamespace(node=CORPUS["ns1"], score=0.5)]
        return [SimpleNamespace(node=CORPUS["ns1"], score=0.8), SimpleNamespace(node=CORPUS["india"], score=0.6)]


class FakeIndex:
    def as_retriever(self, similarity_top_k):
        self.k = similarity_top_k
        return FakeRetriever()


class FakeReranker:
    """Scores a pair high only when the query is English and the chunk is the admission chunk."""
    def predict(self, pairs):
        return [0.97 if ("admitted" in q and "admission" in t) else (0.30 if "admission" in t else 0.05)
                for q, t in pairs]


def fake_translator(text):
    return "When should a dengue patient be admitted to the hospital?"


def test_is_filipino_detector():
    assert is_filipino("Kailan dapat i-admit sa ospital ang pasyenteng may dengue?")
    assert is_filipino("Pwede bang painumin ng ibuprofen ang bata?")
    assert not is_filipino("Is the NS1 rapid diagnostic test recommended?")
    assert not is_filipino("May the CPG recommend ORS?")  # one function word is not enough


def test_run18_translates_taglish_and_uses_max_score():
    r = Run18RAG(FakeIndex(), reranker=FakeReranker(), translator=fake_translator)
    hits = r.retrieve("Kailan dapat i-admit sa ospital ang pasyenteng may dengue?")
    assert r.last_retrieval_query.startswith("When should")
    assert hits[0]["chunk_id"] == "c_admit"
    assert hits[0]["score"] == 0.97          # max over original and translated query
    assert r.relevant(hits)                  # passes gate 0.12


def test_run18_english_query_not_translated():
    calls = []
    r = Run18RAG(FakeIndex(), reranker=FakeReranker(), translator=lambda t: calls.append(t) or t)
    r.retrieve("When should a dengue patient be admitted?")
    assert calls == []


def test_run18_settings_and_requires_reranker():
    idx = FakeIndex()
    r = Run18RAG(idx, reranker=FakeReranker(), translator=fake_translator)
    assert (r.top_k, r.secondary_cutoff, r.cutoff) == (
        RUN18_SETTINGS["top_k"], RUN18_SETTINGS["secondary_cutoff"], RUN18_SETTINGS["gate"])
    assert idx.k == RUN18_SETTINGS["candidate_k"]
    with pytest.raises(ValueError):
        Run18RAG(FakeIndex(), reranker=None)


def test_prompt_v4_and_refusal_detection():
    msgs = build_messages_v4("q", [{"text": "t", "pages": "34", "source_doc": "India NCVBDC 2023",
                                     "source_role": "supporting"}])
    assert msgs[0]["content"] == SYSTEM_PROMPT_V4
    assert "India NCVBDC 2023 p. 34" in msgs[1]["content"]
    assert "supporting guidance from India NCVBDC" in msgs[1]["content"]
    assert is_refusal_v4(REFUSAL)
    assert not is_refusal_v4("Not covered by the Philippine DOH Dengue CPG (2023); supporting guidance from "
                             "India NCVBDC (2023) states ... (India NCVBDC 2023, p. 34)")


def test_run18_answer_uses_prompt_v4():
    class EchoLLM:
        def generate(self, messages):
            assert messages[0]["content"] == SYSTEM_PROMPT_V4
            return "The CPG recommends admission (CPG p. 52)."
    r = Run18RAG(FakeIndex(), reranker=FakeReranker(), translator=fake_translator, llm=EchoLLM())
    out = r.answer("Kailan dapat i-admit sa ospital ang pasyenteng may dengue?")
    assert not out["refused"] and out["pipeline"] == "run18" and out["retrieval_query"].startswith("When")
