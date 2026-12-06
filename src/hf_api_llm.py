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
