"""
Groq client for the offline checks. Sends the same request as the app's GroqLLM
(same model, messages, max_tokens, temperature 0.01, streaming) and also records
time to first token, total time and token usage. Every reply is cached on disk, so
a rerun spends no new requests. Rate-limit waits are excluded from the timings.
"""
import os, json, time, hashlib, requests
from common import WORK
from src.hf_api_llm import strip_think_stream

URL = "https://api.groq.com/openai/v1/chat/completions"
CACHE = WORK / "groq_replies.jsonl"


class DailyLimit(RuntimeError):
    pass


class CacheMiss(RuntimeError):
    """Raised in cache-only mode when a reply is not cached yet."""


def _load():
    out = {}
    if CACHE.exists():
        for line in open(CACHE):
            d = json.loads(line)
            out[d["key"]] = d
    return out


class MeasuredGroq:
    _cache = _load()
    remaining = {}
    cache_only = False

    def __init__(self, model_id, family="llama", name=None):
        self.model_id, self.family, self.name = model_id, family, name or model_id
        self.key = os.environ.get("GROQ_API_KEY", "")
        self.calls = []          # stats of each call made through this object (cached or live)
        self.last_error = None

    def _request(self, messages, max_new_tokens):
        body = {"model": self.model_id, "messages": messages, "max_tokens": max_new_tokens,
                "temperature": 0.01, "stream": True, "stream_options": {"include_usage": True}}
        waited = 0.0
        while True:
            t0 = time.perf_counter()
            r = requests.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, stream=True, timeout=90)
            h = r.headers
            if "x-ratelimit-remaining-requests" in h:
                MeasuredGroq.remaining[self.model_id] = (h.get("x-ratelimit-remaining-requests"), h.get("x-ratelimit-remaining-tokens"))
            if r.status_code == 429:
                txt = r.text[:300]
                wait = float(h.get("retry-after", 10))
                if "per day" in txt or "(RPD)" in txt or "(TPD)" in txt or wait > 600:
                    raise DailyLimit(txt)
                time.sleep(wait + 1); waited += wait + 1
                continue
            if not r.ok:
                raise RuntimeError(f"Groq HTTP {r.status_code}: {r.text[:200]}")
            break
        raw, first, usage = [], None, {}
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            p = line[6:].strip()
            if p == "[DONE]":
                break
            d = json.loads(p)
            u = d.get("usage") or (d.get("x_groq") or {}).get("usage")
            if u:
                usage = u
            ch = d.get("choices") or []
            c = (ch[0].get("delta") or {}).get("content") if ch else None
            if c:
                if first is None:
                    first = time.perf_counter() - t0
                raw.append(c)
        total = time.perf_counter() - t0
        text = "".join(strip_think_stream(iter(raw)))
        return dict(text=text, raw="".join(raw), ttft_s=first, latency_s=total, waited_s=waited,
                    input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                    completion_time_s=usage.get("completion_time"), model=self.model_id, ts=time.time())

    def complete(self, messages, max_new_tokens=256):
        key = hashlib.sha1(json.dumps([self.model_id, messages, max_new_tokens], sort_keys=True).encode()).hexdigest()
        if key not in self._cache:
            if self.cache_only or not self.key:
                self.last_error = CacheMiss(key)
                raise self.last_error
            try:
                d = self._request(messages, max_new_tokens)
            except Exception as e:      # kept, so a caller can tell a swallowed failure (rewrite_question) apart
                self.last_error = e
                raise
            d["key"] = key
            with open(CACHE, "a") as f:
                f.write(json.dumps(d) + "\n")
            self._cache[key] = d
            d = dict(d, cached=False)
        else:
            d = dict(self._cache[key], cached=True)
        self.calls.append(d)
        return d

    def stream(self, messages, max_new_tokens=256):
        yield self.complete(messages, max_new_tokens)["text"]
