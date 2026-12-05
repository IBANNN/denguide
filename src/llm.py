"""
Local LLM wrapper for the compared generators (Qwen3-8B, Gemma 4 26B-A4B, and Llama 3.3 70B).

Both models are loaded from Hugging Face in 4-bit NF4 on Colab GPU.
Only one model should be on the GPU at a time: call unload() before loading the other.
"""
import gc
import re
import threading
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          TextIteratorStreamer)

from .config import CONFIG

THINK_BLOCK = re.compile(r"<(?:think|thought)>.*?</(?:think|thought)>", re.DOTALL)


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pick_dtype(name):
    """Choose the compute dtype for one model (see CONFIG["compute_dtype"])."""
    choice = CONFIG["compute_dtype"].get(name, "auto")
    supports_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    if choice == "auto":
        return torch.bfloat16 if supports_bf16 else torch.float16
    if choice == "bf16_or_fp32":
        return torch.bfloat16 if supports_bf16 else torch.float32
    return getattr(torch, choice)


def gpu_memory_gb():
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.memory_allocated() / 1024 ** 3, 2)


class LocalLLM:
    """Load one Hugging Face chat model in 4-bit and generate answers from chat messages."""

    def __init__(self, name, model_id=None):
        self.name = name
        self.model_id = model_id or CONFIG["llms"][name]
        dtype = pick_dtype(name)
        self.dtype = str(dtype).replace("torch.", "")
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, quantization_config=quant, dtype=dtype, device_map="auto")
        self.model.eval()
        low = self.model_id.lower()
        self.is_qwen3 = "qwen3" in low
        self.is_gemma4 = "gemma-4" in low

    # ------------------------------------------------------------ prompt -> tensors
    def _inputs(self, messages):
        extra = {"enable_thinking": False} if (self.is_qwen3 or self.is_gemma4) else {}
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **extra)
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        # The chat template already contains special tokens such as <bos>.
        return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)

    def _gen_kwargs(self, inputs):
        kwargs = dict(**inputs, max_new_tokens=CONFIG["max_new_tokens"],
                      do_sample=CONFIG["do_sample"],
                      pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        if not CONFIG["do_sample"]:
            # Greedy decoding; clear sampling defaults from generation_config to avoid warnings.
            kwargs.update(temperature=None, top_p=None, top_k=None)
        return kwargs

    # ------------------------------------------------------------ generation
    @torch.inference_mode()
    def generate(self, messages):
        """Return the full answer as one string."""
        inputs = self._inputs(messages)
        output = self.model.generate(**self._gen_kwargs(inputs))
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return THINK_BLOCK.sub("", text).strip()

    def generate_with_metrics(self, messages):
        """Generate an answer while recording TTFT, latency, tok/s, and token counts (Cat 06)."""
        t0 = time.perf_counter()
        inputs = self._inputs(messages)
        input_tokens = int(inputs["input_ids"].shape[1])
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = self._gen_kwargs(inputs)
        kwargs["streamer"] = streamer
        error = []

        def _run():
            try:
                with torch.inference_mode():
                    self.model.generate(**kwargs)
            except Exception as exc:
                error.append(exc)
            finally:
                streamer.end()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()

        pieces = []
        ttft_s = None
        for piece in streamer:
            if ttft_s is None and piece:
                ttft_s = time.perf_counter() - t0
            pieces.append(piece)

        thread.join()
        if error:
            raise error[0]

        gen_latency_s = time.perf_counter() - t0
        raw_text = "".join(pieces)
        text = THINK_BLOCK.sub("", raw_text).strip()
        output_tokens = len(self.tokenizer.encode(raw_text, add_special_tokens=False)) if raw_text else 0
        ttft_val = round(ttft_s if ttft_s is not None else gen_latency_s, 3)
        tok_per_s = round(output_tokens / max(gen_latency_s, 1e-6), 2)
        return {
            "text": text,
            "ttft_s": ttft_val,
            "gen_latency_s": round(gen_latency_s, 3),
            "gen_tok_per_s": tok_per_s,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }

    def stream(self, messages):
        """Yield the answer piece by piece (used by the Streamlit app)."""
        inputs = self._inputs(messages)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = self._gen_kwargs(inputs)
        kwargs["streamer"] = streamer
        error = []

        def _run():
            try:
                with torch.inference_mode():
                    self.model.generate(**kwargs)
            except Exception as exc:
                error.append(exc)
            finally:
                streamer.end()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        for piece in streamer:
            yield piece
        thread.join()
        if error:
            raise error[0]

    def smoke_test(self):
        """Quick check right after loading. Empty or odd output usually means a dtype problem."""
        reply = self.generate([{"role": "user", "content": "Reply with the word OK only."}])
        ok = len(reply.strip()) > 0 and "ok" in reply.lower()
        print(f"{self.name} ({self.dtype}): {reply!r} -> {'looks fine' if ok else 'CHECK compute_dtype in CONFIG'}")
        return ok

    def unload(self):
        """Remove the model from the GPU."""
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        free_gpu()
