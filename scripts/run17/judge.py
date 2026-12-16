"""
Cat 04 + Cat 05 with the same single-call rubric prompt Run 16 gave Phi-4
(scripts/run_colab_run15_2docs_3vendor.py PHI4_JUDGE_PROMPT), sent to an independent judge
on Groq. The judge model differs from the answer model. Replies are cached on disk.
Usage: python judge.py [--max-new N]   (reads and writes OUT/tables; needs GROQ_API_KEY)
"""
import sys, os, json, time, hashlib, re, argparse, requests
import numpy as np, pandas as pd
from common import REPO, WORK, OUT
import ast
# The exact prompt text of Run 15/16, read from the script (it imports torch, so no import).
_src = open(REPO / "scripts/run_colab_run15_2docs_3vendor.py", encoding="utf-8").read()
PHI4_JUDGE_PROMPT = next(n.value.value for n in ast.parse(_src).body
                         if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PHI4_JUDGE_PROMPT")


def parse_json_obj(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}
from src.cloud_rag import format_context

JUDGE = "openai/gpt-oss-120b"
CACHE = WORK / "judge_replies.jsonl"
ap = argparse.ArgumentParser(); ap.add_argument("--max-new", type=int, default=999)
a = ap.parse_args()
a.inp, a.out = OUT / "tables/per_query_answers_with_contexts.jsonl", OUT / "tables/cat04_05_judge.csv"
cache = {}
if CACHE.exists():
    for line in open(CACHE):
        d = json.loads(line); cache[d["key"]] = d
KEY = os.environ.get("GROQ_API_KEY", "")


def call(prompt):
    body = {"model": JUDGE, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
            "max_tokens": 1200, "reasoning_effort": "low"}
    while True:
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", json=body,
                          headers={"Authorization": f"Bearer {KEY}"}, timeout=120)
        if r.status_code == 429:
            t = r.text[:300]; w = float(r.headers.get("retry-after", 10))
            if "per day" in t or w > 600:
                raise SystemExit("judge daily limit: " + t)
            time.sleep(w + 1); continue
        r.raise_for_status()
        return r.json(), (r.headers.get("x-ratelimit-remaining-requests"), r.headers.get("x-ratelimit-remaining-tokens"))


rows = [json.loads(l) for l in open(a.inp)]
out, new = [], 0
for d in rows:
    ctx = format_context(d["shown"] or d["used"])
    prompt = PHI4_JUDGE_PROMPT.format(question=d["question"], in_scope=d["in_scope"], reference_answer=d["reference_answer"],
                                      context=ctx[:3000] or "(none - gated refusal)", answer=d["answer"])
    key = hashlib.sha1((JUDGE + prompt).encode()).hexdigest()
    if key not in cache:
        if new >= a.max_new or not KEY:
            out.append({"id": d["id"], "system": d["system"], "set": d["set"], "search": d["search"]}); continue
        js, left = call(prompt); new += 1
        txt = js["choices"][0]["message"].get("content") or ""
        rec = {"key": key, "text": txt, "usage": js.get("usage")}
        with open(CACHE, "a") as f: f.write(json.dumps(rec) + "\n")
        cache[key] = rec
        print(d["system"], d["set"], d["id"], "| left", left, flush=True)
    obj = parse_json_obj(cache[key]["text"])
    row = {"id": d["id"], "system": d["system"], "set": d["set"], "search": d["search"]}
    for k in ("correctness", "completeness", "relevance", "coherence", "hallucination_free"):
        row[f"judge_{k}"] = obj.get(k, np.nan)
    for k in ("ragas_faithfulness", "ragas_response_relevancy", "ragas_context_precision", "ragas_context_recall", "ragas_factual_correctness"):
        row[k] = obj.get(k, np.nan)
    row["judge_rationale"] = obj.get("rationale", "")
    out.append(row)
pd.DataFrame(out).to_csv(a.out, index=False)
print("new judge requests:", new, "| rows without a judge reply:", sum("judge_correctness" not in r for r in out))
