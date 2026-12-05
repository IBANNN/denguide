"""
CPU-only checks of the pipeline. Real models (BGE-M3, Qwen3-8B, Gemma 3 12B) are replaced
by stand-ins from fakes.py, so these tests check the plumbing, not answer quality.

Run:  python -m pytest -q
"""
import pytest

from fakes import FakeLLM, HashEmbedding
from src import evaluate as ev
from src.config import DEV_QUESTIONS
from src.index import build_index, load_index
from src.ingest import run_ingest
from src.rag import REFUSAL, DenguideRAG


@pytest.fixture(scope="module")
def ingest_output():
    return run_ingest()


@pytest.fixture(scope="module")
def rag(ingest_output):
    _, chunks, _ = ingest_output
    build_index(chunks, HashEmbedding(), rebuild=True)
    return DenguideRAG(load_index(HashEmbedding()), llm=FakeLLM(), cutoff=0.30)


def test_ingest_counts(ingest_output):
    paragraphs, chunks, stats = ingest_output
    assert stats["pages_kept"] == 114
    assert 120 <= stats["chunks"] <= 200
    assert stats["tables"] >= 40
    assert all(c["section"] != "REFERENCES" for c in chunks)
    assert all(c["section"] != "Key Clinical Issues and Questions" for c in chunks)


def test_tables_keep_decimals(ingest_output):
    paragraphs, _, _ = ingest_output
    text = " ".join(p["text"] for p in paragraphs if p["kind"] == "table")
    assert "0.89" in text and "0 89." not in text


def test_chunks_have_pages_and_questions(ingest_output):
    _, chunks, _ = ingest_output
    assert all(c["pages"] for c in chunks)
    questions = {c["question"] for c in chunks if c["question"]}
    assert {"1A", "1B", "2", "3", "4", "5", "6", "7", "8"} <= questions


def test_input_validation():
    assert DenguideRAG.validate("") is not None
    assert DenguideRAG.validate("x" * 1000) is not None
    assert DenguideRAG.validate("Is ORS recommended?") is None


def test_retrieval_and_refusal(rag):
    hits = rag.retrieve("Should ORS be given to patients with probable dengue?")
    assert len(hits) == rag.top_k
    assert hits == sorted(hits, key=lambda h: h["score"], reverse=True)
    high_cutoff = DenguideRAG(rag.retriever._index, cutoff=0.999)
    assert high_cutoff.answer("What antibiotic should be given for leptospirosis?")["answer"] == REFUSAL


def test_evaluation_on_dev_set(rag):
    dev = ev.load_questions(DEV_QUESTIONS)
    assert len(dev) == 40
    table = ev.retrieval_table(rag, dev)
    metrics = ev.retrieval_metrics(table)
    assert 0 <= metrics[f"recall@{rag.top_k}"] <= 1
    cutoff, curve = ev.tune_cutoff(table)
    assert 0.3 <= cutoff <= 0.8
    results = ev.run_questions(rag, dev, "fake")
    summary = ev.summarize({"fake": results})
    assert {"refusal_accuracy", "latency_mean_s"} <= set(summary.columns)


def test_llm_pick_dtype_and_think_strip():
    from unittest.mock import patch
    import torch
    from src import llm

    with patch("torch.cuda.is_available", return_value=False):
        assert llm.pick_dtype("Qwen3-8B") == torch.float16
        assert llm.pick_dtype("Gemma 4 26B-A4B") == torch.float32

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 9)),
        patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
        assert llm.pick_dtype("Qwen3-8B") == torch.bfloat16
        assert llm.pick_dtype("Gemma 4 26B-A4B") == torch.bfloat16

    assert llm.THINK_BLOCK.sub("", "<think>hidden</think>Answer (CPG p. 26)").strip() == "Answer (CPG p. 26)"


def test_llm_stream_error_and_unload():
    from unittest.mock import MagicMock
    import torch
    from src import llm

    inst = object.__new__(llm.LocalLLM)
    inst.is_qwen3 = False
    inst.tokenizer = MagicMock(pad_token_id=0, eos_token_id=0)
    inst.model = MagicMock()
    inst.model.generate.side_effect = RuntimeError("simulated OOM")
    inst._inputs = lambda messages: {"input_ids": torch.tensor([[1]])}

    with pytest.raises(RuntimeError, match="simulated OOM"):
        list(inst.stream([{"role": "user", "content": "hi"}]))

    inst.unload()
    inst.unload()


def test_evaluate_helpers(tmp_path):
    sample = tmp_path / "sample.txt"
    sample.write_text("denguide", encoding="utf-8")
    digest = ev.file_sha256(sample)
    assert len(digest) == 64

    pages = ev.cited_pages("See (CPG p. 26, 27) and (CPG p. 104-105).")
    assert pages == {"26", "27", "104", "105"}


def test_ndcg_and_retrieval_metrics():
    import pandas as pd

    assert ev._ndcg([True, False, False, False]) == 1.0
    assert ev._ndcg([False, False, False, False]) == 0.0
    assert round(ev._ndcg([False, True, False, False]), 4) == 0.6309

    sample = pd.DataFrame([
        {"in_scope": 1, "relevant_flags": [True, False, False, False]},
        {"in_scope": 1, "relevant_flags": [False, True, False, False]},
        {"in_scope": 0, "relevant_flags": [False, False, False, False]},
    ])
    m = ev.retrieval_metrics(sample)
    assert m["n_in_scope"] == 2
    assert m["recall@4"] == 1.0
    assert m["mrr"] == 0.75
    assert m["ndcg@4"] == 0.815

def test_prompt_v31_and_rubric_metrics():
    import pandas as pd
    from src import rag, evaluate as ev, metrics_rubric as mr

    assert rag.PROMPT_VERSION == "v3.5"
    assert "strictly in English" in rag.SYSTEM_PROMPT

    # Check F1@K in retrieval_metrics
    tbl = pd.DataFrame([
        {"in_scope": 1, "relevant_flags": [True, False]},
        {"in_scope": 1, "relevant_flags": [True, True]},
    ])
    rm = ev.retrieval_metrics(tbl)
    assert rm["precision@2"] == 0.75
    assert rm["recall@2"] == 1.0
    assert rm["f1@2"] == 0.833

    # Check ROUGE, citation stripping, efficiency, and master summary table
    df = pd.DataFrame([
        {
            "id": "Q1", "in_scope": 1, "refused": False,
            "question": "Is NS1 recommended?",
            "reference_answer": "Yes, NS1 RDT is recommended for suspected dengue.",
            "answer": "Yes, NS1 RDT is recommended for suspected dengue (CPG p. 26).",
            "relevant_flags": [True, False],
            "latency_s": 4.2, "ttft_s": 0.9, "gen_tok_per_s": 18.5,
            "input_tokens": 410, "output_tokens": 32, "total_tokens": 442,
        }
    ])
    assert "(CPG" not in mr.strip_citations(df["answer"].iloc[0])
    df = mr.compute_rouge_df(df)
    assert df["rouge1_f1"].iloc[0] == 1.0
    assert df["rougeL_f1"].iloc[0] == 1.0

    summary = mr.build_rubric_summary_table({"TestModel": df})
    assert summary["f1@K"].iloc[0] == 0.667
    assert summary["ttft_s_mean"].iloc[0] == 0.9
    assert summary["gen_tok_per_s_mean"].iloc[0] == 18.5
    assert summary["total_tokens_mean"].iloc[0] == 442.0


def test_reranker_reorders_and_gates():
    from types import SimpleNamespace
    from src.rag import DenguideRAG

    class FakeNode:
        def __init__(self, nid, text, pages):
            self.node_id = nid
            self._text = text
            self.metadata = {"pages": pages}
        def get_content(self):
            return self._text

    class FakeRetriever:
        def retrieve(self, q):
            return [
                SimpleNamespace(node=FakeNode("c1", "less relevant", "10"), score=0.9),
                SimpleNamespace(node=FakeNode("c2", "exact answer", "26"), score=0.7),
                SimpleNamespace(node=FakeNode("c3", "noise", "99"), score=0.6),
            ]

    class FakeIndex:
        def as_retriever(self, similarity_top_k):
            return FakeRetriever()

    class FakeReranker:
        def predict(self, pairs):
            return [0.20, 0.91, 0.05]

    r = DenguideRAG(FakeIndex(), top_k=2, reranker=FakeReranker(), candidate_k=3)
    hits = r.retrieve("test question")
    assert len(hits) == 1  # Adaptive K drops 0.20 < 0.35
    assert hits[0]["chunk_id"] == "c2"
    assert hits[0]["score"] == 0.91
    assert len(r.relevant(hits)) == 1


def test_source_citation_validation_catches_wrong_source():
    """Verify (source_id, page) validator catches citing an India NCVBDC page as DOH CPG (U48 bug)."""
    from src import evaluate as ev

    doh_hit = [{"source_id": "doh_cpg_2023", "source_doc": "DOH CPG 2023", "pages": "26"}]
    ncv_hit = [{"source_id": "india_ncvbdc_2023", "source_doc": "India NCVBDC 2023", "pages": "6,7,8"}]

    ok_doh = ev.validate_source_citations("NS1 RDT is recommended (CPG p. 26).", doh_hit)
    assert ok_doh["source_citation_valid"] is True

    ok_ncv = ev.validate_source_citations("Incubation is 4-6 days (India NCVBDC 2023, p. 6).", ncv_hit)
    assert ok_ncv["source_citation_valid"] is True

    bad_u48 = ev.validate_source_citations("Incubation is 4-6 days (CPG p. 6).", ncv_hit)
    assert bad_u48["source_citation_valid"] is False
    assert "doh_cpg_2023:p.6" in bad_u48["wrong_source_citations"]


def test_source_policy_enforcement_in_code():
    """Verify source_policy is enforced in code before context reaches the LLM."""
    from src.rag import DenguideRAG, build_messages

    class _DummyIndex:
        def as_retriever(self, similarity_top_k=2):
            return None

    ncv_only = [{
        "chunk_id": "ncv_001", "source_id": "india_ncvbdc_2023",
        "source_doc": "India NCVBDC 2023", "source_role": "supporting",
        "pages": "6", "score": 0.99, "text": "Incubation period is 4-6 days.",
    }]
    rag_strict = DenguideRAG(_DummyIndex(), cutoff=0.35, source_policy="primary_required")
    assert rag_strict.relevant(ncv_only) == []

    rag_labeled = DenguideRAG(_DummyIndex(), cutoff=0.35, source_policy="supporting_labeled")
    assert len(rag_labeled.relevant(ncv_only)) == 1
    msgs = build_messages("What is the incubation period?", ncv_only)
    assert "India NCVBDC (2023)" in msgs[1]["content"]


def test_build_rag_factory_parity():
    """Verify build_rag() wires candidate_k and cutoff consistently with zero post-init mutation."""
    from src.config import CONFIG
    from src.rag import build_rag

    seen = {}

    class _DummyIndex:
        def as_retriever(self, similarity_top_k=2):
            seen["k"] = similarity_top_k
            return None

    class _DummyReranker:
        def predict(self, pairs):
            return [0.9] * len(pairs)

    rag_rr = build_rag(_DummyIndex(), use_reranker=True, reranker=_DummyReranker())
    assert rag_rr.candidate_k == CONFIG["candidate_k"] == 10
    assert seen["k"] == 10
    assert rag_rr.cutoff == CONFIG["reranker_cutoff"]

    rag_dense = build_rag(_DummyIndex(), use_reranker=False)
    assert rag_dense.candidate_k == CONFIG["top_k"] == 2
    assert seen["k"] == 2
    assert rag_dense.cutoff == CONFIG["sim_cutoff"]


def test_retrieval_metrics_separates_fixed_k_and_adaptive_k():
    """Verify retrieval_metrics() labels variable-length lists as @adaptive rather than inferring @1."""
    import pandas as pd
    from src import evaluate as ev

    df = pd.DataFrame([
        {"in_scope": 1, "relevant_flags": [True]},
        {"in_scope": 1, "relevant_flags": [False, True]},
    ])
    m_adap = ev.retrieval_metrics(df)
    assert "precision@adaptive" in m_adap
    assert "hit_rate@adaptive" in m_adap
    assert m_adap["avg_k"] == 1.5
    assert m_adap["k_distribution"] == {1: 1, 2: 1}

    df_fixed = pd.DataFrame([
        {"in_scope": 1, "relevant_flags": [True, False]},
        {"in_scope": 1, "relevant_flags": [False, True]},
    ])
    m_fix = ev.retrieval_metrics(df_fixed, fixed_k=2)
    assert "precision@2" in m_fix and m_fix["hit_rate@2"] == 1.0
