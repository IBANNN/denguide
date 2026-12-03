"""
Query pipeline: question -> retrieve candidates -> optional cross-encoder rerank -> cutoff gate -> grounded prompt -> LLM answer.
"""
import time

from .config import CONFIG
from .index import score_to_cosine

REFUSAL = "This question is not covered by the DOH Dengue Clinical Practice Guideline (2023)."

# Prompt versions: v1 (Run 01-03), v2 (Run 04-06), v3 (Run 07-08),
# v3.1 (Run 09+): locks English queries strictly to English (fixes Gemma Filipino over-triggering).
PROMPT_VERSION = "v3.1"

SYSTEM_PROMPT = f"""You are Denguide, an assistant for Filipino primary care providers.
You answer questions using only the excerpts from the DOH Clinical Practice Guideline on Dengue (2023) given in the user message.

Rules:
1. Use only facts stated in the excerpts. Do not add outside medical knowledge or your own explanations.
2. End every sentence with a citation in the form (CPG p. X), using ONLY the page numbers printed in the "[Excerpt N | CPG p. ...]" headers—never cite study counts or table numbers (e.g., n = 93) as pages.
3. Write about the guideline in the third person, for example "The CPG recommends" or "The CPG suggests". Never write "we recommend" or "we suggest".
4. Keep the guideline's own verb (recommends, suggests, recommends against, or suggests against). Whenever the excerpts state the strength of recommendation and certainty of evidence (e.g., Strong recommendation, Low certainty of evidence), you MUST include both.
5. Excerpts from the section RECOMMENDATIONS FROM OTHER GROUPS are not DOH recommendations. Leave them out, or name the group, for example "WHO (2009) suggests".
6. If the excerpts do not directly answer the question—or if the question asks about a specific drug, herb, test, or intervention that is not named in the excerpts—reply ONLY with: "{REFUSAL}" Do not substitute a different intervention from the excerpts.
7. Do not give patient-specific doses or diagnoses that the excerpts do not state.
8. Match the exact language of the question. If the question is written in English, you MUST write your entire response strictly in English. Only reply in natural Filipino or Taglish if the question itself contains Filipino or Tagalog words, keeping clinical/medical terms and citations "(CPG p. X)" in English.
9. Be concise: at most 150 words unless a list is needed."""


def get_reranker(device=None):
    """Load the multilingual cross-encoder reranker (BAAI/bge-reranker-v2-m3)."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(
        CONFIG["reranker_model"],
        max_length=CONFIG.get("reranker_max_length", 512),
        device=device,
    )


def format_context(hits):
    """Number each excerpt and label it with its page and section."""
    blocks = []
    for i, h in enumerate(hits, 1):
        pages = h["pages"].replace(",", ", ")
        src = h.get("source_doc", "DOH CPG 2023")
        blocks.append(f"[Excerpt {i} | {src}, p. {pages}]\n{h['text']}")
    return "\n\n".join(blocks)


def build_messages(question, hits):
    user = (f"Guideline excerpts:\n\n{format_context(hits)}\n\n"
            f"Question: {question}\n\nAnswer using only the excerpts above.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def is_refusal(answer):
    a = answer.lower()
    return "not covered by the doh dengue" in a or a.strip() == REFUSAL.lower()


class DenguideRAG:
    """Retriever + optional cross-encoder reranker + optional LLM."""

    def __init__(self, index, llm=None, top_k=None, cutoff=None, reranker=None, candidate_k=None):
        self.top_k = top_k or CONFIG["top_k"]
        self.reranker = reranker
        self.candidate_k = (candidate_k or CONFIG.get("candidate_k", 10)) if reranker is not None else self.top_k
        default_cutoff = CONFIG.get("reranker_cutoff", 0.5917) if reranker is not None else CONFIG["sim_cutoff"]
        self.cutoff = default_cutoff if cutoff is None else cutoff
        self.retriever = index.as_retriever(similarity_top_k=self.candidate_k)
        self.llm = llm

    # ------------------------------------------------------------ input checks
    @staticmethod
    def validate(question):
        """Return an error message for bad input, or None when the question is fine."""
        if question is None or not question.strip():
            return "Please type a question."
        if len(question) > CONFIG["max_query_chars"]:
            return f"Please shorten the question to {CONFIG['max_query_chars']} characters or fewer."
        if len(question.strip()) < 3:
            return "The question is too short."
        return None

    # ------------------------------------------------------------ retrieval
    def retrieve(self, question):
        """Top-k chunks, best first. Uses cross-encoder score when reranker is set, else dense cosine."""
        hits = []
        for r in self.retriever.retrieve(question):
            m = r.node.metadata
            dense_score = round(score_to_cosine(r.score), 4)
            hits.append({
                "chunk_id": r.node.node_id, "source_doc": m.get("source_doc", "DOH CPG 2023"), "text": r.node.get_content(),
                "score": dense_score, "dense_score": dense_score,
                "pages": str(m.get("pages", "")), "question": m.get("question", ""),
                "section": m.get("section", ""), "chapter": m.get("chapter", ""),
            })
        if self.reranker is not None and hits:
            ce_scores = self.reranker.predict([(question, h["text"]) for h in hits])
            for h, s in zip(hits, ce_scores):
                h["score"] = round(float(s), 4)
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:self.top_k]

    def relevant(self, hits):
        """
        The cutoff is a gate on the best hit, the same score tune_cutoff() uses.
        If the best hit passes, the LLM gets all top-k hits; a lower-ranked chunk can hold the answer.
        """
        if hits and hits[0]["score"] >= self.cutoff:
            return hits
        return []

    # ------------------------------------------------------------ full answer
    def answer(self, question):
        """Run the whole pipeline and return a result dict (used by evaluation)."""
        start = time.perf_counter()
        result = {
            "question": question, "answer": "", "refused": False, "error": None,
            "retrieved": [], "used": [], "latency_s": None,
            "ttft_s": None, "gen_tok_per_s": None,
            "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
        }
        error = self.validate(question)
        if error:
            result.update(error=error, latency_s=0.0)
            return result
        hits = self.retrieve(question)
        used = self.relevant(hits)
        result.update(retrieved=hits, used=used)
        if not used:                                   # nothing similar enough: refuse, no LLM call
            result.update(answer=REFUSAL, refused=True)
        elif self.llm is None:
            result["answer"] = "(retrieval only) " + used[0]["text"][:400]
        else:
            msgs = build_messages(question, used)
            if hasattr(self.llm, "generate_with_metrics"):
                m = self.llm.generate_with_metrics(msgs)
                text = m["text"]
                result.update(
                    answer=text, refused=is_refusal(text),
                    ttft_s=m["ttft_s"], gen_tok_per_s=m["gen_tok_per_s"],
                    input_tokens=m["input_tokens"], output_tokens=m["output_tokens"],
                    total_tokens=m["total_tokens"],
                )
            else:
                text = self.llm.generate(msgs)
                result.update(answer=text, refused=is_refusal(text))
        result["latency_s"] = round(time.perf_counter() - start, 2)
        return result

    def stream_answer(self, question, used_hits):
        """Yield answer pieces for the app. used_hits come from retrieve() + relevant()."""
        if not used_hits:
            yield REFUSAL
            return
        yield from self.llm.stream(build_messages(question, used_hits))
