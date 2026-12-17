# Denguide Run 18 app on a CPU Hugging Face Space (Run 22). Answers via Groq (secret GROQ_API_KEY).
FROM python:3.11-slim
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY --chown=user . .
USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    DENGUIDE_DIR=/home/user/denguide \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
# The 187-chunk index ships prebuilt (prebuilt_index/chroma_db). Download the three models at build time
# so the first visitor doesn't wait.
RUN mkdir -p /home/user/denguide && cp -r prebuilt_index/chroma_db /home/user/denguide/ && \
    python -c "import sys; sys.path.insert(0, '.'); \
from src.config import ensure_dirs; ensure_dirs(); \
from src.index import get_embed_model, load_or_build_2docs_index; load_or_build_2docs_index(get_embed_model(device='cpu')); \
from src.rag import get_reranker; get_reranker(device='cpu'); \
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; \
AutoTokenizer.from_pretrained('Helsinki-NLP/opus-mt-tl-en'); AutoModelForSeq2SeqLM.from_pretrained('Helsinki-NLP/opus-mt-tl-en')"
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
