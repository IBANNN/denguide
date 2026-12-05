"""
Query pipeline: question -> bilingual retrieval normalization -> retrieve candidates ->
optional cross-encoder rerank (Adaptive K in [1, 3]) -> cutoff gate -> grounded prompt -> LLM answer.
"""
import re
import time

from .config import CONFIG
from .index import score_to_cosine

REFUSAL = "This question is not covered by the DOH Dengue Clinical Practice Guideline (2023)."

# Prompt versions: v1 (Run 01-03), v2 (Run 04-06), v3 (Run 07-08),
# v3.1 (Run 09-10): locks English queries strictly to English.
# v3.2 (Run 11): concise 1-3 sentences (<= 80 words) leading with CPG recommendation & certainty/strength.
PROMPT_VERSION = "v3.3"

SYSTEM_PROMPT = f"""You are Denguide, an assistant for Filipino primary care providers.
You answer questions using only the excerpts from the DOH Clinical Practice Guideline on Dengue (2023) given in the user message.

Rules:
1. Use only facts stated in the excerpts. Do not add outside medical knowledge or your own explanations.
2. End every sentence with a citation in the form (CPG p. X), using ONLY the page numbers printed in the "[Excerpt N | ...]" headers—never cite study counts or table numbers (e.g., n = 93) as pages.
3. Write about the guideline in the third person, for example "The CPG recommends" or "The CPG suggests". Never write "we recommend" or "we suggest".
4. Keep the guideline's own verb (recommends, suggests, recommends against, or suggests against). Whenever the excerpts state the strength of recommendation and certainty of evidence (e.g., Strong recommendation, Low certainty of evidence), you MUST include both.
5. Excerpts from the section RECOMMENDATIONS FROM OTHER GROUPS are not DOH recommendations. Leave them out, or name the group, for example "WHO (2009) suggests".
6. If the excerpts do not directly answer the question—or if the question asks about a specific drug, herb, test, or intervention that is not named in the excerpts—reply ONLY with: "{REFUSAL}" Do not substitute a different intervention from the excerpts.
7. Do not give patient-specific doses or diagnoses that the excerpts do not state.
8. Match the exact language of the question. If the question is written in English, you MUST write your entire response strictly in English. Only reply in natural Filipino or Taglish if the question itself contains Filipino or Tagalog words, keeping clinical/medical terms and citations "(CPG p. X)" in English.
9. Be concise and direct: answer in 1 to 3 sentences (at most 80 words) unless a clinical list is strictly needed. Lead directly with the CPG recommendation direction, exact numerical figures (percentages, sensitivity, odds/risk ratios, 95% CI), and the strength of recommendation and certainty of evidence whenever stated in the excerpts."""

# General Filipino/Taglish -> English clinical glossary for retrieval-only query normalization
# (Original Tagalog/Taglish question is still sent to the LLM so responses stay in Taglish.)
FILIPINO_CLINICAL_GLOSSARY = {
    "buntis": "pregnant pregnancy",
    "pagbubuntis": "pregnancy",
    "lagnat": "fever",
    "nilalagnat": "fever",
    "araw": "days",
    "pitong araw": "7 days more than 5 days after symptom onset IgM IgG",
    "lampas limang araw": "more than 5 days after symptom onset IgM IgG",
    "sapat na ba": "sufficient alone behavioral measures",
    "hindi magka-dengue": "prevent dengue prevention",
    "iwas": "prevent prevention",
    "pitong": "7 seven",
    "tatlong": "3 three",
    "limang": "5 five",
    "i-admit": "hospital admission in-hospital management",
    "ma-admit": "hospital admission in-hospital management",
    "ospital": "hospital admission",
    "kailangan": "recommended indicated",
    "dapat": "should recommended",
    "pwede": "can recommended",
    "puwede": "can recommended",
    "gamitin": "use",
    "inumin": "oral take",
    "pasyente": "patient",
    "bata": "child pediatric",
    "matanda": "adult",
    "dugo": "blood",
    "pagdurugo": "bleeding hemorrhage",
    "sakit ng tiyan": "abdominal pain",
    "pagsusuka": "vomiting",
    "tubig": "oral fluids hydration",
    "gamot": "medication treatment",
    "dahon ng papaya": "Carica papaya leaf extract",
    "papaya": "Carica papaya leaf",
    "lamok": "mosquito repellent",
    "pagsusuri": "diagnostic test",
    "tumaas": "increase",
    "bumaba": "decrease",
    "paano": "how",
    "kailan": "when",
    "anong": "what",
    "ano": "what",
}


def normalize_retrieval_query(question):
    """Append English clinical glosses when Filipino/Taglish words appear (retrieval only)."""
    low = question.lower()
    glosses = []
    for fil, eng in FILIPINO_CLINICAL_GLOSSARY.items():
        if re.search(rf"\b{re.escape(fil)}\b", low):
            glosses.append(eng)
    if not glosses:
        return question
    return f"{question} ({'; '.join(dict.fromkeys(glosses))})"


def get_reranker(device=None):
    """Load the multilingual cross-encoder reranker (BAAI/bge-reranker-v2-m3)."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(
        CONFIG["reranker_model"],
        max_length=CONFIG.get("reranker_max_length", 512),
        device=device,
    )


def format_context(hits):
    """Number each excerpt and label it with its source document and page."""
    blocks = []
    for i, h in enumerate(hits, 1):
        pages = h["pages"].replace(",", ", ")
        src = h.get("source_doc", "DOH CPG 2023")
        tag = "CPG" if src == "DOH CPG 2023" else src
        blocks.append(f"[Excerpt {i} | {tag} p. {pages}]\n{h['text']}")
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
    """Retriever + optional cross-encoder reranker (with Adaptive K) + optional LLM."""

    def __init__(self, index, llm=None, top_k=None, cutoff=None, reranker=None,
                 candidate_k=None, adaptive_k=None, secondary_cutoff=None):
        self.top_k = top_k or CONFIG["top_k"]
        self.reranker = reranker
        self.candidate_k = (candidate_k or CONFIG.get("candidate_k", 10)) if reranker is not None else self.top_k
        default_cutoff = CONFIG.get("reranker_cutoff", 0.35) if reranker is not None else CONFIG["sim_cutoff"]
        self.cutoff = default_cutoff if cutoff is None else cutoff
        self.adaptive_k = CONFIG.get("adaptive_k", True) if adaptive_k is None else adaptive_k
        self.secondary_cutoff = (
            CONFIG.get("secondary_reranker_cutoff", 0.35) if secondary_cutoff is None else secondary_cutoff
        )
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
        """Top-k chunks, best first. Uses bilingual normalization + optional cross-encoder + Adaptive K."""
        ret_query = normalize_retrieval_query(question)
        hits = []
        for r in self.retriever.retrieve(ret_query):
            m = r.node.metadata
            dense_score = round(score_to_cosine(r.score), 4)
            hits.append({
                "chunk_id": r.node.node_id,
                "source_doc": m.get("source_doc", "DOH CPG 2023"),
                "text": r.node.get_content(),
                "score": dense_score, "dense_score": dense_score,
                "pages": str(m.get("pages", "")), "question": m.get("question", ""),
                "section": m.get("section", ""), "chapter": m.get("chapter", ""),
            })
        if self.reranker is not None and hits:
            ce_scores = self.reranker.predict([(ret_query, h["text"]) for h in hits])
            for h, s in zip(hits, ce_scores):
                h["score"] = round(float(s), 4)
        hits.sort(key=lambda h: h["score"], reverse=True)
        top_hits = hits[:self.top_k]
        if self.reranker is not None and self.adaptive_k and len(top_hits) > 1:
            kept = [top_hits[0]] + [h for h in top_hits[1:] if h["score"] >= self.secondary_cutoff]
            return kept
        return top_hits

    def relevant(self, hits):
        """Gate on the best hit; if it passes, the LLM receives all kept top hits."""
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
        if not used:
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
