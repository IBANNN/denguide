from src.groq_llm import GroqLLM, strip_think_stream


def test_strip_think_removes_reasoning_block():
    pieces = ["<thi", "nk>secret", " plan</think>\n", "The CPG ", "recommends."]
    assert "".join(strip_think_stream(pieces)) == "The CPG recommends."


def test_generate_joins_stream(monkeypatch):
    llm = GroqLLM("Llama 3.3 70B", api_key="test")
    monkeypatch.setattr(llm, "stream", lambda messages, max_new_tokens=256: iter(["Not covered ", "by the DOH Dengue CPG (2023)."]))
    assert llm.generate([]) == "Not covered by the DOH Dengue CPG (2023)."


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    try:
        GroqLLM("Llama 3.3 70B")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")
