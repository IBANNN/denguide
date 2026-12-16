"""
Run 18 query pipeline (language-neutral retrieval gate), used by the app's reranker mode.

Differences from src/rag.py (which is unchanged and still used for dense-only mode):
  * Filipino/Taglish questions (>= 2 common Tagalog function words) are translated to English with
    Helsinki-NLP/opus-mt-tl-en for retrieval only; the LLM still receives the original question.
  * Query mode "max": dense candidates for the original and translated question are merged, and each
    candidate's reranker score is the max over the two queries.
  * No bilingual glossary (its unseen-question entries were removed in Run 17/18).
  * top_k 5, secondary cutoff 0.95, gate 0.12 (chosen on dev v3 in Run 18).
  * Prompt v4: two-source wording, answers when the excerpts partly cover the question, <= 100 words.

See runs/Run18_language_neutral_gate/README.md for the evidence. Out-of-scope questions now mostly pass
the gate, so refusal relies on Prompt v4 rule 6 (not yet measured with an LLM).
"""
import re
import time

from .config import CONFIG, resolve_source_meta
from .index import score_to_cosine
from .rag import REFUSAL, DenguideRAG, format_context

PIPELINE_VERSION = "run18"
PROMPT_VERSION = "v4"
MT_MODEL = "Helsinki-NLP/opus-mt-tl-en"
RUN18_SETTINGS = {"top_k": 5, "secondary_cutoff": 0.95, "gate": 0.12, "candidate_k": 10}

TAGALOG_WORDS = {
    "ang", "ng", "nang", "ba", "po", "na", "sa", "mga", "si", "ni", "ko", "mo", "niya", "kung", "yung",
    "ano", "anong", "pwede", "puwede", "kailangan", "dapat", "lang", "para", "hindi", "oo", "siya",
    "ito", "iyan", "yan", "kapag", "kasi", "pero", "naman", "talaga", "daw", "raw", "din", "rin",
    "ako", "ka", "natin", "namin", "nila", "kayo", "sila", "kanya", "kelan", "kailan", "paano",
    "bakit", "ilang", "gaano", "magkano", "may", "wala", "meron", "ay", "nasa", "pag", "ganito",
}

SYSTEM_PROMPT_V4 = f"""You are Denguide, an assistant for Filipino primary care providers.
You answer questions using only the guideline excerpts given in the user message. Excerpts come from the Philippine DOH Clinical Practice Guideline on Dengue (2023), the primary source, and sometimes from the India NCVBDC National Guidelines for Clinical Management of Dengue Fever (2023), a supporting reference.

Rules:
1. Use only facts stated in the excerpts. Do not add outside medical knowledge or your own explanations.
2. Cite every sentence with the excerpt it came from, matching its "[Excerpt N | <SOURCE> p. X]" header: (CPG p. X) for DOH CPG excerpts and (India NCVBDC 2023, p. X) for India NCVBDC excerpts. Never cite an India NCVBDC excerpt as (CPG p. X), and never cite study counts or table numbers as pages.
3. Write about the guideline in the third person, for example "The CPG recommends". Never write "we recommend" or "we suggest".
4. Keep the guideline's own verb (recommends, suggests, recommends against, suggests against). When the excerpts state the strength of recommendation and certainty of evidence, include both.
5. Excerpts from the section RECOMMENDATIONS FROM OTHER GROUPS are not DOH recommendations. Name the group, for example "WHO (2009) suggests".
6. If the excerpts answer the question, even partly or in different words from the question, answer with what they say and briefly note anything they do not cover. Reply ONLY with "{REFUSAL}" when none of the excerpts address the topic of the question. Never substitute a different drug, herb, test or intervention for the one asked about.
7. Do not give patient-specific doses or diagnoses that the excerpts do not state.
8. Match the language of the question. English questions get English answers. Reply in natural Filipino or Taglish only if the question contains Filipino or Tagalog words, keeping clinical terms and citations in English.
9. Be concise: 1 to 4 sentences, at most 100 words. Use a short list only when the excerpts give a list. For yes/no questions start with "Yes." or "No." (or "Oo." / "Hindi.")."""


def is_filipino(question):
    toks = re.findall(r"[a-zA-Z\-]+", (question or "").lower())
    return sum(t in TAGALOG_WORDS for t in toks) >= 2


class MarianTranslator:
    """Lazy Tagalog->English translator. Falls back to returning the input if the model can't load."""

    def __init__(self, model_name=MT_MODEL, device=None):
        self.model_name, self.device = model_name, device
        self._tok = self._model = None
        self.available = None

    def _load(self):
        if self.available is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(dev).eval()
            self.device, self.available = dev, True
        except Exception:
            self.available = False

    def __call__(self, text):
        self._load()
        if not self.available:
            return text
        import torch
        enc = self._tok([text], return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            out = self._model.generate(**enc, max_new_tokens=128, num_beams=4)
        return self._tok.decode(out[0], skip_special_tokens=True)


def build_messages_v4(question, hits):
    has_primary = any(h.get("source_role", "primary") == "primary" for h in hits)
    note = ""
    if hits and not has_primary:
        note = (
            "\n\nNOTE: None of the excerpts below are from the Philippine DOH CPG (2023). "
            "Begin by stating 'Not covered by the Philippine DOH Dengue CPG (2023); supporting guidance from India NCVBDC (2023) states...' "
            "and cite ONLY (India NCVBDC 2023, p. X)."
        )
    user = (f"Guideline excerpts:\n\n{format_context(hits)}{note}\n\n"
            f"Question: {question}\n\nAnswer using only the excerpts above.")
    return [{"role": "system", "content": SYSTEM_PROMPT_V4}, {"role": "user", "content": user}]


def is_refusal_v4(answer):
    a = str(answer).strip().lower()
    if "supporting guidance" in a:
        return False
    return a.startswith(REFUSAL.lower().rstrip("."))


class Run18RAG(DenguideRAG):
    """Reranker pipeline with translated-query retrieval ("max" mode) and Prompt v4."""

    def __init__(self, index, reranker, llm=None, translator=None, source_policy=None,
                 top_k=None, secondary_cutoff=None, gate=None, candidate_k=None):
        if reranker is None:
            raise ValueError("Run18RAG needs a reranker; use src.rag.build_rag for dense-only mode.")
        s = RUN18_SETTINGS
        super().__init__(
            index=index, llm=llm, reranker=reranker,
            top_k=top_k or s["top_k"], cutoff=s["gate"] if gate is None else gate,
            candidate_k=candidate_k or s["candidate_k"], adaptive_k=True,
            secondary_cutoff=s["secondary_cutoff"] if secondary_cutoff is None else secondary_cutoff,
            source_policy=source_policy,
        )
        self.translator = translator if translator is not None else MarianTranslator()
        self.last_retrieval_query = None

    def retrieval_queries(self, question):
        if is_filipino(question):
            translated = (self.translator(question) or "").strip()
            if translated and translated.lower() != question.lower():
                return [question, translated]
        return [question]

    def _dense(self, query):
        hits = {}
        for r in self.retriever.retrieve(query):
            m = r.node.metadata
            smeta = resolve_source_meta(m.get("source_doc", "DOH CPG 2023"))
            dense = round(score_to_cosine(r.score), 4)
            hits[r.node.node_id] = {
                "chunk_id": r.node.node_id,
                "source_id": m.get("source_id", smeta["source_id"]),
                "source_doc": smeta["source_doc"],
                "source_role": m.get("source_role", smeta["source_role"]),
                "jurisdiction": m.get("jurisdiction", smeta["jurisdiction"]),
                "text": r.node.get_content(), "score": dense, "dense_score": dense,
                "pages": str(m.get("pages", "")), "question": m.get("question", ""),
                "section": m.get("section", ""), "chapter": m.get("chapter", ""),
            }
        return hits

    def retrieve(self, question):
        queries = self.retrieval_queries(question)
        self.last_retrieval_query = queries[-1]
        merged = {}
        for q in queries:
            for cid, h in self._dense(q).items():
                merged.setdefault(cid, h)
        hits = list(merged.values())
        if hits:
            best = None
            for q in queries:
                scores = [float(s) for s in self.reranker.predict([(q, h["text"]) for h in hits])]
                best = scores if best is None else [max(a, b) for a, b in zip(best, scores)]
            for h, s in zip(hits, best):
                h["score"] = round(s, 4)
        hits.sort(key=lambda h: h["score"], reverse=True)
        top = hits[:self.top_k]
        if len(top) > 1:
            top = [top[0]] + [h for h in top[1:] if h["score"] >= self.secondary_cutoff]
        return top

    def answer(self, question):
        start = time.perf_counter()
        result = {"question": question, "answer": "", "refused": False, "error": None,
                  "retrieved": [], "used": [], "latency_s": None, "retrieval_query": None,
                  "pipeline": PIPELINE_VERSION, "prompt_version": PROMPT_VERSION}
        error = self.validate(question)
        if error:
            result.update(error=error, latency_s=0.0)
            return result
        hits = self.retrieve(question)
        used = self.relevant(hits)
        result.update(retrieved=hits, used=used, retrieval_query=self.last_retrieval_query)
        if not used:
            result.update(answer=REFUSAL, refused=True)
        elif self.llm is None:
            result["answer"] = "(retrieval only) " + used[0]["text"][:400]
        else:
            text = self.llm.generate(build_messages_v4(question, used))
            result.update(answer=text, refused=is_refusal_v4(text))
        result["latency_s"] = round(time.perf_counter() - start, 2)
        return result

    def stream_answer(self, question, used_hits):
        if not used_hits:
            yield REFUSAL
            return
        yield from self.llm.stream(build_messages_v4(question, used_hits))


def build_rag_run18(index, reranker, llm=None, translator=None, source_policy=None):
    return Run18RAG(index=index, reranker=reranker, llm=llm, translator=translator,
                    source_policy=source_policy or CONFIG.get("source_policy", "supporting_labeled"))
