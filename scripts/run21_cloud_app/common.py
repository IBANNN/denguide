"""
Run 21 and 22 shared pieces (cloud app evaluation): the app's own classes, a disk cache for reranker scores and query vectors,
the dev question sets, and source-aware page relevance.

Paths (environment variables, all optional):
  RUN21_OUT           output folder (default runs/Run21_cloud_app_query_understanding)
  RUN21_RERANKER_DIR  local folder with onnx/model_int8.onnx and tokenizer.json (default: download)
  BGE_M3_ONNX_DIR     local BGE-M3 ONNX folder; only needed for the dense-search rows
  RUN21_REWRITE_SKIP  restate rule: "none" = every question (Run 22, the app default);
                      a number = only when the best DOH reranker score is below it.
                      Run 21 restated below 0.95 on the best piece of any source: commit 0df18ca.
"""
import hashlib, json, os, subprocess, sys, time, importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import numpy as np, pandas as pd                     # noqa: E402
from src import cloud_rag as cr                      # noqa: E402
from src.config import CONFIG                        # noqa: E402

OUT = Path(os.environ.get("RUN21_OUT", REPO / "runs" / "Run21_cloud_app_query_understanding"))
_skip = os.environ.get("RUN21_REWRITE_SKIP")
if _skip is not None:
    CONFIG["rewrite_skip_score"] = None if _skip.strip().lower() in ("", "none") else float(_skip)
WORK = OUT / "work"
WORK.mkdir(parents=True, exist_ok=True)
BASE_COMMIT = "5789b1d"                              # the deployed app before the fix
APP_MODEL = "qwen/qwen3.8-27b"                       # every Groq label in the app resolves to it (Dec 2026)
C, V = cr.load_cloud_store()


def load_baseline():
    """The deployed cloud_rag.py at BASE_COMMIT, loaded from git history as module `base_cloud_rag`."""
    import tempfile
    path = Path(tempfile.gettempdir()) / f"denguide_base_cloud_rag_{BASE_COMMIT}.py"
    if not path.exists():
        src = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:src/cloud_rag.py"],
                             capture_output=True, text=True, check=True).stdout
        path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("base_cloud_rag", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def new_reranker(threads=None):
    d = os.environ.get("RUN21_RERANKER_DIR")
    if d:
        return cr.OnnxReranker(f"{d}/onnx/model_int8.onnx", f"{d}/tokenizer.json", threads=threads)
    return cr.OnnxReranker(threads=threads)


class CachedReranker:
    """The app's OnnxReranker (one pair at a time) with a disk cache: same scores, no repeat work."""
    path = WORK / "reranker_scores.json"

    def __init__(self):
        self.inner = None
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.seconds = []

    @staticmethod
    def _key(q, t):
        return hashlib.sha1((q + "\x00" + t).encode()).hexdigest()

    def predict(self, pairs, batch_size=1):
        keys = [self._key(q, t) for q, t in pairs]
        todo = [(k, p) for k, p in zip(keys, pairs) if k not in self.cache]
        if todo:
            if self.inner is None:
                self.inner = new_reranker(threads=4)
            t0 = time.perf_counter()
            sc = self.inner.predict([p for _, p in todo], batch_size=batch_size)
            if len(todo) == len(pairs):
                self.seconds.append(time.perf_counter() - t0)
            for (k, _), s in zip(todo, sc):
                self.cache[k] = float(s)
        return np.asarray([self.cache[k] for k in keys], dtype=np.float32)

    def save(self):
        self.path.write_text(json.dumps(self.cache))


_EMB_PATH = WORK / "query_vectors.npz"           # BGE-M3 vectors of search queries (text -> vector)


def _load_emb():
    if not _EMB_PATH.exists():
        return {}
    z = np.load(_EMB_PATH, allow_pickle=False)
    return dict(zip(z["texts"].tolist(), z["vectors"]))


_emb = _load_emb()
_m3 = {}


def dense_available():
    return bool(os.environ.get("BGE_M3_ONNX_DIR")) or bool(_emb)


def embed_query(text):
    """BGE-M3 query vector (ONNX, CLS token, L2-normalized): the same vector the HF API returns."""
    t = cr.normalize_query(text)
    if t not in _emb:
        if not _m3:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            d = os.environ["BGE_M3_ONNX_DIR"]
            _m3["tok"] = Tokenizer.from_file(f"{d}/tokenizer.json"); _m3["tok"].enable_truncation(1024)
            _m3["sess"] = ort.InferenceSession(f"{d}/model.onnx", providers=["CPUExecutionProvider"])
            _m3["names"] = {i.name for i in _m3["sess"].get_inputs()}
        e = _m3["tok"].encode(t)
        feed = {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)}
        h = _m3["sess"].run(None, {k: v for k, v in feed.items() if k in _m3["names"]})[0]
        v = h[0, 0] if h.ndim == 3 else h[0]
        _emb[t] = (v / np.linalg.norm(v)).astype(np.float32)
    return _emb[t]


def save_emb():
    if _emb:
        texts = list(_emb)
        np.savez_compressed(_EMB_PATH, texts=np.array(texts), vectors=np.stack([_emb[t] for t in texts]))


def make_rag(search, reranker=None, **kw):
    rag = cr.CloudDenguideRAG(C, V, token=None, reranker=reranker, **kw)
    if search == "dense":
        rag._embed_query = embed_query
    return rag


def load_questions():
    """Dev questions only. The unseen set is never read here."""
    dev = pd.read_csv(REPO / "eval/dev/dev_questions.csv", dtype={"gold_pages": str, "id": str}).assign(set="clean")
    messy = pd.read_csv(REPO / "eval/dev/dev_messy_questions.csv", dtype={"gold_pages": str, "id": str}).assign(set="messy")
    ref = dev.set_index("id")["reference_answer"].to_dict()
    messy["reference_answer"] = messy["source_id"].map(ref)
    q = pd.concat([dev, messy], ignore_index=True)
    q["gold_pages"] = q["gold_pages"].fillna("")
    q["in_scope"] = q["in_scope"].astype(int)
    return q


def gold(pages):
    return {p.strip() for p in str(pages).split(";") if p.strip() and p.strip() != "nan"}


def hit_pages(h):
    return {p.strip() for p in str(h["pages"]).replace(";", ",").split(",") if p.strip()}


def is_relevant(h, g):
    """Source-aware: a piece counts only if it is a DOH CPG piece on a gold page."""
    return h.get("source_role") == "primary" and bool(g & hit_pages(h))
