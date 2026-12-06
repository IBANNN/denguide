"""
Cloud LLM adapter for Hugging Face Spaces (CPU tier) using HF Inference API.
Matches LocalLLM's .stream(messages) and .unload() interface without touching local GPU code.
"""
import os
from huggingface_hub import InferenceClient

from src.config import CONFIG


def strip_think_stream(chunks):
    """Yield text from a token stream while stripping any <think>...</think> reasoning block."""
    buf = ""
    in_think = False
    for piece in chunks:
        if not piece:
            continue
        buf += piece
        while buf:
            if in_think:
                end = buf.find("</think>")
                if end == -1:
                    buf = buf[-8:] if len(buf) > 8 else buf
                    break
                buf = buf[end + len("</think>"):].lstrip("\n")
                in_think = False
            else:
                start = buf.find("<think>")
                if start != -1:
                    if start > 0:
                        yield buf[:start]
                    buf = buf[start + len("<think>"):]
                    in_think = True
                elif "<" in buf and any("<think>".startswith(buf[i:]) for i in range(len(buf)) if buf[i] == "<"):
                    idx = buf.rfind("<")
                    if idx > 0:
                        yield buf[:idx]
                        buf = buf[idx:]
                    break
                else:
                    yield buf
                    buf = ""
    if buf and not in_think:
        yield buf


class HFInferenceLLM:
    def __init__(self, name, token=None):
        self.name = name
        self.model_id = CONFIG["llms"][name]
        self.token = token or os.environ.get("HF_TOKEN")
        if not self.token:
            raise RuntimeError("HF_TOKEN is not set in environment or Space Secrets.")
        self.client = InferenceClient(model=self.model_id, token=self.token)

    def stream(self, messages, max_new_tokens=256):
        response = self.client.chat_completion(
            messages=messages,
            max_tokens=max_new_tokens,
            temperature=0.01,
            stream=True,
        )

        def _raw_pieces():
            for chunk in response:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    yield content

        yield from strip_think_stream(_raw_pieces())

    def unload(self):
        return None


GROQ_MODEL_MAP = {
    "Qwen3-8B": "qwen/qwen3-32b",
    "Gemma 4 26B-A4B": "llama-3.3-70b-versatile",
    "Llama 3.3 70B": "llama-3.3-70b-versatile",
}


class GroqLLM:
    """Free-tier OpenAI-compatible streaming client for Groq (no extra SDK required)."""

    def __init__(self, name, api_key=None):
        self.name = name
        self.model_id = GROQ_MODEL_MAP.get(name, "llama-3.3-70b-versatile")
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment or Streamlit Secrets.")

    def stream(self, messages, max_new_tokens=256):
        import json
        import requests

        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_id,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.01,
                "stream": True,
            },
            stream=True,
            timeout=60,
        )
        resp.raise_for_status()

        def _raw_pieces():
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                payload = raw_line[6:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                choices = data.get("choices") or []
                if not choices:
                    continue
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content

        yield from strip_think_stream(_raw_pieces())

    def unload(self):
        return None
