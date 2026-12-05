"""
Step 2 of the indexing pipeline: chunks -> BGE-M3 embeddings -> persistent Chroma collection.

The collection uses cosine distance. LlamaIndex reports a score of exp(-distance),
so retrieval code converts it back to cosine similarity with 1 + ln(score).
"""
import math

import chromadb
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

import json
from pathlib import Path
from .config import CONFIG, CHROMA_DIR, resolve_source_meta

META_KEYS = ["source_id", "source_doc", "source_role", "jurisdiction", "issuer", "version",
             "pages", "page_start", "page_end", "chapter", "question",
             "question_title", "section", "n_words"]


def get_embed_model(device=None):
    """Load BGE-M3 through the LlamaIndex Hugging Face integration (downloads ~2.3 GB once)."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(
        model_name=CONFIG["embed_model"],
        max_length=CONFIG["embed_max_length"],
        embed_batch_size=16,
        normalize=True,
        device=device,
    )


def move_embed_model(embed_model, device):
    """
    Move BGE-M3 to another device ("cpu" or "cuda") without reloading it.
    On the T4, the LLM needs the GPU memory: Gemma 3 12B in float32 ran out of memory with BGE-M3
    on the GPU (Run 05). Query embedding on the CPU adds well under a second per question.
    """
    model = getattr(embed_model, "_model", None)        # the SentenceTransformer inside LlamaIndex
    if model is None:
        raise AttributeError("Embedding model has no _model; check the llama-index-embeddings-huggingface version.")
    model.to(device)
    if hasattr(embed_model, "_device"):
        embed_model._device = device                     # some versions pass this device to encode()
    return str(next(model.parameters()).device)


def _collection(rebuild=False, collection_name=None):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    name = collection_name or CONFIG["collection"]
    if rebuild and name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    return client.get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}})


def chunks_to_nodes(chunks):
    """Wrap each chunk dict in a LlamaIndex TextNode. Metadata is stored but not embedded."""
    nodes = []
    for c in chunks:
        smeta = resolve_source_meta(c.get("source_doc", "DOH CPG 2023"))
        meta = {k: c.get(k, smeta.get(k, "")) for k in META_KEYS}
        node = TextNode(id_=str(c["chunk_id"]), text=c["text"], metadata=meta)
        # The section header is already inside the text, so metadata is kept out of
        # the embedding and out of the LLM prompt (we format the prompt ourselves).
        node.excluded_embed_metadata_keys = META_KEYS
        node.excluded_llm_metadata_keys = META_KEYS
        nodes.append(node)
    return nodes


def build_index(chunks, embed_model, rebuild=True, collection_name=None):
    """Embed all chunks and store them in Chroma. Returns (index, collection)."""
    collection = _collection(rebuild=rebuild, collection_name=collection_name)
    storage = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=collection))
    index = VectorStoreIndex(chunks_to_nodes(chunks), storage_context=storage,
                             embed_model=embed_model, show_progress=True)
    return index, collection


def load_index(embed_model, collection_name=None, expected_count=None):
    """Re-open the saved Chroma collection without re-embedding, with optional count validation."""
    collection = _collection(rebuild=False, collection_name=collection_name)
    cnt = collection.count()
    if cnt == 0:
        raise RuntimeError(f"Chroma collection '{collection.name}' is empty. Run the indexing step first.")
    if expected_count is not None and cnt != expected_count:
        raise RuntimeError(f"Chroma collection '{collection.name}' has {cnt} chunks, expected {expected_count}.")
    store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model)


def score_to_cosine(score):
    """Convert the LlamaIndex Chroma score exp(-cosine_distance) back to cosine similarity."""
    return 1.0 + math.log(score) if score and score > 0 else -1.0


def load_or_build_2docs_index(embed_model, rebuild=False):
    """Load or build the persistent versioned 2-document Chroma collection (187 chunks)."""
    chunks_path = Path(CONFIG["chunks_2docs_path"])
    chunks = [json.loads(l) for l in chunks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    col_name = CONFIG["collection_2docs"]
    col = _collection(rebuild=False, collection_name=col_name)
    if rebuild or col.count() != len(chunks):
        index, _ = build_index(chunks, embed_model, rebuild=True, collection_name=col_name)
        return index
    return load_index(embed_model, collection_name=col_name, expected_count=len(chunks))
