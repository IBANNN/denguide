"""
Query understanding: rewrite a messy user question into a clear search question.

Users type in many ways: typos, jumbled word order, short forms, Taglish, follow-ups
such as "what about for kids?". Search scores drop on such text, and the relevance gate
then refuses questions that the guideline does answer. This step asks the answer model to
restate the question in plain clinical English before search. Search then runs on both
the original and the rewritten question. The answer is still written for the original
question, so the reply keeps the user's own language.
"""
import re

REWRITE_PROMPT = """You turn a user's message into one clear search question for a dengue clinical practice guideline.

Rules:
1. Keep the user's meaning. Do not answer the question and do not add facts.
2. Fix spelling, word order and grammar. Translate Filipino or Taglish into English.
3. Expand short forms and use the guideline's clinical terms, for example:
   ORS = oral rehydration solution, IVF = intravenous fluids, CBC = complete blood count,
   PPI or omeprazole = acid suppressants (proton pump inhibitors), RDT = rapid diagnostic test,
   NS1 = NS1 antigen test, tawa-tawa = Euphorbia hirta, papaya leaf = Carica papaya leaf extract,
   admit = in-hospital management, pt = patient.
4. The guideline is built around these key clinical questions. When the message asks about one of them,
   reuse that question's wording and keep the user's specific detail (a number, a test, a herb, a patient group):
{topics}
   The guideline also has background facts, for example dengue cases and deaths, test accuracy and its intended users.
5. If the message is a follow-up, use the earlier messages to make it a complete question.
6. If the message is not about dengue or health, return it translated to English and nothing more.
7. Output only the rewritten question on one line, with no labels, quotes or explanations."""

# The 9 key clinical questions of the DOH CPG 2023 (Questions 1A to 8), lightly shortened, with the
# herbs named in Question 7. They tell the rewrite step how the guideline phrases each topic.
GUIDELINE_QUESTIONS = [
    "Should dengue NS1 rapid diagnostic tests (RDT) be used to diagnose acute dengue infection in suspected patients?",
    "Should dengue NS1/IgM/IgG and dengue IgM/IgG rapid diagnostic test kits be used to diagnose dengue infection in suspected patients?",
    "What clinical findings and laboratory parameters should be used to identify patients that require in-hospital management?",
    "Should regular complete blood count (CBC) determination be done to monitor disease progression among dengue patients in primary care?",
    "Should oral rehydration solution (ORS) be given to patients with mild dengue or dengue without warning signs to prevent disease progression?",
    "Should acid suppressants be used among probable or confirmed dengue patients to prevent abdominal pain or gastrointestinal bleeding?",
    "Should acid suppressants be used to treat abdominal pain or gastrointestinal bleeding among probable or confirmed dengue patients?",
    "Should herbal medicines available locally (tawa-tawa, Carica papaya leaf, others) be used to treat probable or confirmed dengue patients?",
    "Should non-DEET-based mosquito repellents be used for individuals at risk for dengue to prevent infection?",
]
REWRITE_PROMPT = REWRITE_PROMPT.format(topics="\n".join(f"   - {q}" for q in GUIDELINE_QUESTIONS))

MAX_REWRITE_CHARS = 300


def build_rewrite_messages(question, history=None, family=None):
    """Chat messages for the rewrite call. history is a list of earlier user questions."""
    earlier = [h for h in (history or []) if h and h.strip()][-3:]
    context = ""
    if earlier:
        context = "Earlier messages from the user:\n" + "\n".join(f"- {h.strip()}" for h in earlier) + "\n\n"
    user = f"{context}Message to rewrite: {question.strip()}"
    if family == "qwen":
        user += " /no_think"   # Qwen3: skip the thinking block, the rewrite is short
    return [{"role": "system", "content": REWRITE_PROMPT},
            {"role": "user", "content": user}]


def clean_rewrite(text):
    """Keep the first non-empty line, strip labels and quotes. None when unusable."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    line = re.sub(r"^(rewritten question|question|search question)\s*:\s*", "", lines[0], flags=re.I)
    line = line.strip().strip('"').strip("'").strip()
    if len(line) < 3 or len(line) > MAX_REWRITE_CHARS:
        return None
    return line


def rewrite_question(llm, question, history=None, max_new_tokens=160):
    """
    Return a clean English search question, or None if the model fails.
    llm is any client with .stream(messages[, max_new_tokens]) (Groq, HF API or local).
    A failure never blocks the answer: search then runs on the original question only.
    """
    if llm is None:
        return None
    msgs = build_rewrite_messages(question, history, getattr(llm, "family", None))
    try:
        try:
            pieces = llm.stream(msgs, max_new_tokens=max_new_tokens)
        except TypeError:          # LocalLLM.stream(messages) has no token argument
            pieces = llm.stream(msgs)
        rewritten = clean_rewrite("".join(pieces))
    except Exception:
        return None
    if rewritten and rewritten.strip().lower() == question.strip().lower():
        return None
    return rewritten
