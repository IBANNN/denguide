"""
Isolated multi-source RAG retrieval experiment:
Compares DOH CPG 2023 only vs. CPG + WHO SEARO 1999 + WHO WPRO 2013 + WHO TDR 2016.
Writes only to outputs/chroma_db_multisource/ and runs/Exp_MultiSource_4docs/.
"""
import argparse
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import chromadb
import pandas as pd
import pymupdf
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.config import CONFIG, REPO_DIR
from src.evaluate import load_questions, retrieval_metrics
from src.index import get_embed_model, score_to_cosine
from src.ingest import (
    _split_long,
    clean_text,
    extract_paragraphs,
    join_lines,
    make_chunks,
    read_page,
    save_jsonl,
)

RAW_DIR = REPO_DIR / "data" / "raw"
OUT_DIR = REPO_DIR / "runs" / "Exp_MultiSource_4docs"
CHROMA_DOH_SRC = REPO_DIR / "outputs" / "chroma_db"
CHROMA_MULTI_DIR = REPO_DIR / "outputs" / "chroma_db_multisource"
DEV_CSV = REPO_DIR / "eval" / "dev" / "dev_questions.csv"
UNSEEN_CSV = REPO_DIR / "outputs" / "eval" / "unseen" / "unseen_questions.csv"

WHO_DOCS = [
    (
        "WHO_SEARO_1999",
        RAW_DIR / "RefDoc_Health_WHO_Regional_Guidelines_on_Dengue_DHF_Prevention_Control.pdf",
        range(9, 102),   # Chapters 1-end before Annex I (p.102)
    ),
    (
        "WHO_WPRO_2013",
        RAW_DIR / "dengue-clinical-management-facilitators-training-manual.pdf",
        range(17, 72),   # Modules 2-8D (skip Module 1 icebreakers & p.72-76 wrap-up/blanks)
    ),
    (
        "WHO_TDR_2016",
        RAW_DIR / "technical-handbook-for-dengue-surveillance-dengue-outbreak-predictiondetection-and-outbreak-response-model-contingency-plan.pdf",
        range(13, 62),   # Chapters 1-4 before Bibliography (p.62)
    ),
]

NOISE_LINE = re.compile(
    r"^(?:dengue and dengue haemorrhagic fever|"
    r"comprehensive guidelines for prevention and control of dengue/dhf|"
    r"training manual|chapter\s+\d+|module\s+\d+[a-z]?:.*|\d{1,3}|[ivxlc]+)$",
    re.IGNORECASE,
)
META_KEYS = [
    "source_doc", "pages", "page_start", "page_end",
    "chapter", "question", "question_title", "section", "n_words",
]


def extract_who_chunks(tag, pdf_path, keep_pages):
    """Clean, extract, and pack one WHO PDF using Denguide's exact chunk_words/overlap settings."""
    max_words = CONFIG["chunk_words"]
    overlap_words = CONFIG["overlap_words"]
    min_words = CONFIG["min_chunk_words"]

    units = []  # (text, pdf_page_str)
    carried_header = None
    with pymupdf.open(pdf_path) as doc:
        for pdf_page in keep_pages:
            page = doc[pdf_page - 1]
            _, items, carried_header = read_page(page, carried_header)
            p_str = str(pdf_page)
            for _, kind, content in items:
                if kind == "table":
                    tbl = "[Table] " + "\n".join(content)
                    for piece in _split_long(tbl, max_words):
                        if piece.strip():
                            units.append((piece.strip(), p_str))
                    continue
                buf = []
                for raw_line in content:
                    ln = raw_line.strip()
                    if not ln:
                        para = join_lines(buf)
                        buf = []
                        if para:
                            for piece in _split_long(para, max_words):
                                units.append((piece.strip(), p_str))
                    elif NOISE_LINE.match(clean_text(ln)):
                        continue
                    else:
                        buf.append(ln)
                if buf:
                    para = join_lines(buf)
                    if para:
                        for piece in _split_long(para, max_words):
                            units.append((piece.strip(), p_str))

    chunks, body, pages, overlap = [], [], [], ""
    header = f"Source: {tag}"

    def flush():
        nonlocal body, pages, overlap
        text = "\n".join(body).strip()
        if len(text.split()) >= min_words:
            full = header + "\n" + (("... " + overlap + "\n") if overlap else "") + text
            chunks.append({
                "chunk_id": f"{tag}_chunk_{len(chunks):04d}",
                "source_doc": tag,
                "text": full,
                "pages": ",".join(pages),
                "page_start": pages[0],
                "page_end": pages[-1],
                "chapter": tag,
                "question": "",
                "question_title": "",
                "section": "",
                "n_words": len(full.split()),
            })
            words = text.split()
            overlap = " ".join(words[-overlap_words:]) if overlap_words else ""
        body, pages = [], []

    for text, p_str in units:
        if body and len(" ".join(body + [text]).split()) > max_words:
            flush()
        body.append(text)
        if p_str not in pages:
            pages.append(p_str)
    flush()
    return chunks


def build_all_chunks():
    """Combine exact DOH CPG 2023 chunks with the 3 cleaned WHO PDFs."""
    doh_chunks = make_chunks(extract_paragraphs())
    for c in doh_chunks:
        c["source_doc"] = "DOH_CPG_2023"
        c["chunk_id"] = f"DOH_CPG_2023_{c['chunk_id']}"

    all_chunks = list(doh_chunks)
    for tag, path, keep_pages in WHO_DOCS:
        who_chunks = extract_who_chunks(tag, path, keep_pages)
        all_chunks.extend(who_chunks)

    counts = Counter(c["source_doc"] for c in all_chunks)
    print("\n=== Chunk Counts by Source Document ===")
    for k, v in counts.items():
        print(f"  {k:16s}: {v:4d} chunks")
    print(f"  {'TOTAL':16s}: {len(all_chunks):4d} chunks")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_jsonl(all_chunks, OUT_DIR / "chunks_multisource.jsonl")
    return all_chunks


def build_or_load_multi_index(chunks, embed_model, rebuild=False):
    """Build or reuse isolated ChromaDB index at outputs/chroma_db_multisource/."""
    CHROMA_MULTI_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_MULTI_DIR))
    col_name = "denguide_multisource"
    existing = [c.name for c in client.list_collections()]
    if rebuild and col_name in existing:
        client.delete_collection(col_name)
        existing.remove(col_name)

    col = client.get_or_create_collection(col_name, configuration={"hnsw": {"space": "cosine"}})
    if col.count() == len(chunks) and not rebuild:
        print(f"\nReusing cached multi-source index ({col.count()} vectors) at {CHROMA_MULTI_DIR}")
        return VectorStoreIndex.from_vector_store(ChromaVectorStore(chroma_collection=col), embed_model=embed_model)

    if col.count() > 0:
        client.delete_collection(col_name)
        col = client.get_or_create_collection(col_name, configuration={"hnsw": {"space": "cosine"}})

    nodes = []
    for c in chunks:
        node = TextNode(id_=c["chunk_id"], text=c["text"], metadata={k: c[k] for k in META_KEYS})
        node.excluded_embed_metadata_keys = META_KEYS
        node.excluded_llm_metadata_keys = META_KEYS
        nodes.append(node)

    print(f"\nEmbedding {len(nodes)} chunks with BGE-M3 into {CHROMA_MULTI_DIR} ...")
    storage = StorageContext.from_defaults(vector_store=ChromaVectorStore(chroma_collection=col))
    return VectorStoreIndex(nodes, storage_context=storage, embed_model=embed_model, show_progress=True)


def parse_pages(val):
    return {p.strip().lower() for p in re.split(r"[,;\s|]+", str(val or "")) if p.strip() and p.strip().lower() != "nan"}


def evaluate_index(index, questions, label):
    """Run Top-K retrieval evaluation with strict DOH gold-page matching and source tracking."""
    retriever = index.as_retriever(similarity_top_k=CONFIG["top_k"])
    cutoff = CONFIG.get("score_cutoff", 0.61)
    rows = []
    source_counter = Counter()
    oos_false_passes = []

    for q in questions.itertuples():
        results = retriever.retrieve(q.question)
        gold = parse_pages(q.gold_pages)
        hits = []
        for r in results:
            meta = r.node.metadata or {}
            src = meta.get("source_doc", "DOH_CPG_2023")
            pages = parse_pages(meta.get("pages", ""))
            score = round(score_to_cosine(r.score), 4)
            is_rel = (src == "DOH_CPG_2023") and bool(gold & pages)
            hits.append((src, meta.get("pages", ""), score, is_rel))
            source_counter[src] += 1

        top_score = hits[0][2] if hits else -1.0
        passed_gate = top_score >= cutoff
        if q.in_scope == 0 and passed_gate:
            oos_false_passes.append((q.id, top_score, hits[0][0], q.question[:65]))

        rows.append({
            "id": q.id,
            "type": q.type,
            "in_scope": int(q.in_scope),
            "top_score": top_score,
            "passed_gate": int(passed_gate),
            "retrieved_sources": " | ".join(h[0] for h in hits),
            "retrieved_pages": " | ".join(h[1] for h in hits),
            "relevant_flags": [h[3] for h in hits],
        })

    df = pd.DataFrame(rows)
    rm = retrieval_metrics(df)
    in_df = df[df["in_scope"] == 1]
    oos_df = df[df["in_scope"] == 0]
    in_pass = int(in_df["passed_gate"].sum())
    oos_ref = int((oos_df["passed_gate"] == 0).sum())
    gate_acc = round((in_pass + oos_ref) / len(df), 3)

    total_hits = sum(source_counter.values()) or 1
    summary = {
        "corpus": label,
        **rm,
        "gate_acc@0.61": gate_acc,
        "in_scope_passed": f"{in_pass}/{len(in_df)}",
        "oos_refused": f"{oos_ref}/{len(oos_df)}",
        "pct_DOH_in_top4": round(100 * source_counter["DOH_CPG_2023"] / total_hits, 1),
        "pct_SEARO_in_top4": round(100 * source_counter["WHO_SEARO_1999"] / total_hits, 1),
        "pct_WPRO_in_top4": round(100 * source_counter["WHO_WPRO_2013"] / total_hits, 1),
        "pct_TDR_in_top4": round(100 * source_counter["WHO_TDR_2016"] / total_hits, 1),
    }
    return df, summary, oos_false_passes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of multi-source Chroma index")
    args = parser.parse_args()

    chunks = build_all_chunks()
    embed_model = get_embed_model(device="cpu")
    multi_index = build_or_load_multi_index(chunks, embed_model, rebuild=args.rebuild)

    # Open DOH-only baseline from a temp copy so outputs/chroma_db is never touched
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        doh_copy = Path(tmp) / "chroma_db"
        shutil.copytree(CHROMA_DOH_SRC, doh_copy)
        doh_client = chromadb.PersistentClient(path=str(doh_copy))
        doh_col = doh_client.get_collection(CONFIG["collection"])
        doh_index = VectorStoreIndex.from_vector_store(
            ChromaVectorStore(chroma_collection=doh_col), embed_model=embed_model
        )

        all_summaries = []
        datasets = [("dev_40", DEV_CSV)]
        if UNSEEN_CSV.exists():
            datasets.append(("unseen_50", UNSEEN_CSV))

        for ds_name, csv_path in datasets:
            qs = load_questions(csv_path)
            doh_df, doh_sum, doh_oos = evaluate_index(doh_index, qs, f"{ds_name} | DOH-only")
            mul_df, mul_sum, mul_oos = evaluate_index(multi_index, qs, f"{ds_name} | 4-Docs")
            all_summaries.extend([doh_sum, mul_sum])

            doh_df.to_csv(OUT_DIR / f"{ds_name}_doh_only.csv", index=False)
            mul_df.to_csv(OUT_DIR / f"{ds_name}_4docs.csv", index=False)

            if mul_oos:
                print(f"\n[{ds_name}] OOS questions that FALSELY PASSED >= 0.61 in 4-Docs:")
                for qid, sc, src, txt in mul_oos:
                    print(f"  {qid} (score={sc}, top_source={src}): {txt}")

        sum_df = pd.DataFrame(all_summaries)
        sum_df.to_csv(OUT_DIR / "summary_comparison.csv", index=False)
        print("\n=== SIDE-BY-SIDE RETRIEVAL COMPARISON (DOH-only vs. 4-Docs) ===")
        print(sum_df.to_string(index=False))
        print(f"\nSaved all outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
