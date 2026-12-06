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
    "Qwen3-8B": ("qwen/qwen3-32b", "qwen"),
    "Gemma 4 26B-A4B": ("gemma2-9b-it", "gemma"),
    "Llama 3.3 70B": ("llama-3.3-70b-versatile", "llama"),
}
_GROQ_LIVE_CACHE = {}
_NON_CHAT_TOKENS = ("whisper", "tts", "guard", "embed", "playai", "orpheus", "vision", "audio", "prompt-guard")


class GroqLLM:
    """Free-tier OpenAI-compatible streaming client for Groq with live model auto-discovery."""

    def __init__(self, name, api_key=None):
        self.name = name
        self.default_id, self.family = GROQ_MODEL_MAP.get(name, ("llama-3.3-70b-versatile", "llama"))
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not set in environment or Streamlit Secrets.")

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _resolve_live_model(self):
        import requests

        if self.name in _GROQ_LIVE_CACHE:
            return _GROQ_LIVE_CACHE[self.name]
        r = requests.get("https://api.groq.com/openai/v1/models", headers=self._headers(), timeout=20)
        r.raise_for_status()
        ids = [
            m["id"] for m in (r.json().get("data") or [])
            if m.get("id") and not any(tok in m["id"].lower() for tok in _NON_CHAT_TOKENS)
        ]
        if not ids:
            raise RuntimeError("No active chat models returned by Groq /openai/v1/models.")
        if self.default_id in ids:
            chosen = self.default_id
        else:
            fam_matches = [m for m in ids if self.family in m.lower()]
            pool = fam_matches or [m for m in ids if "llama" in m.lower()] or ids
            # Prefer larger / versatile / instruct models
            chosen = next((m for m in pool if any(k in m.lower() for k in ("70b", "32b", "27b", "versatile", "instant"))), pool[0])
        _GROQ_LIVE_CACHE[self.name] = chosen
        return chosen

    def _post_stream(self, model_id, messages, max_new_tokens):
        import requests

        return requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=self._headers(),
            json={
                "model": model_id,
                "messages": messages,
                "max_tokens": max_new_tokens,
                "temperature": 0.01,
                "stream": True,
            },
            stream=True,
            timeout=60,
        )

    def stream(self, messages, max_new_tokens=256):
        import json

        model_id = _GROQ_LIVE_CACHE.get(self.name) or self._resolve_live_model()
        resp = self._post_stream(model_id, messages, max_new_tokens)
        if resp.status_code in (400, 404):
            _GROQ_LIVE_CACHE.pop(self.name, None)
            model_id = self._resolve_live_model()
            resp = self._post_stream(model_id, messages, max_new_tokens)
        if not resp.ok:
            raise RuntimeError(f"Groq HTTP {resp.status_code} ({model_id}): {resp.text[:180]}")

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
