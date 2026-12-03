"""
Dedicated cleaner & chunker for the supporting guideline:
  data/raw/National Guidelines for Clinical Management of Dengue Fever 2023.pdf
  (NCVBDC / Ministry of Health & Family Welfare, Government of India, 2023)

Domain-aware filtering (aligned with Philippine DOH CPG 2023 primary-care scope):
  - Excludes pp. 1-22 (covers, blanks, ministerial messages, TOC, abbreviations).
  - Excludes p. 24 (India-only national outbreak scenario).
  - Excludes pp. 28, 35, 41 (incubation period & tourniquet test outside DOH CPG scope).
  - Excludes p. 54 (Sec. 6.1.7 RDT non-recommendation contradicting DOH CPG 2023 + India lab network).
  - Excludes pp. 47-51, 57-76, 79-88 (inpatient PICU/DSS IV fluids, steroids, COVID-19, nursing, annexure, refs).
  - Keeps 23 clean primary-care-aligned pages: global context, virus/pathophysiology, clinical phases,
    warning signs, differential diagnosis, ELISA/PCR lab basics, primary triage, outpatient Group A, and PHC referral.
"""
import re
from pathlib import Path

import pymupdf

from .config import CONFIG, REPO_DIR
from .ingest import _split_long, clean_text, extract_paragraphs, join_lines, make_chunks, read_page

NCVBDC_PDF_PATH = REPO_DIR / "data" / "raw" / "National Guidelines for Clinical Management of Dengue Fever 2023.pdf"

# Curated 1-based PDF pages aligned with primary-care dengue support (non-conflicting with DOH CPG 2023)
KEEP_NCVBDC_PAGES = [
    23, 25,                                # Ch 1.1 Global Scenario (skip p.24 India scenario)
    26, 27, 28, 29, 30, 31, 32, 33,        # Ch 2 Epidemiology & Ch 3 Pathophysiology (skip p.34 diagram)
    35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46,  # Ch 4 Clinical Phases/Exam/Warning Signs/Diff Dx & Ch 5.1-5.2 (skip p.39 diagram)
    52, 53,                                # Ch 6.1.1-6.1.6 Lab Diagnostics (skip p.54 conflicting RDT & India lab network)
    55, 56,                                # Ch 7.1-7.2 Primary Triage & Outpatient Mild Dengue (Group A)
    77, 78,                                # Ch 10 Primary Health Care (PHC) Level Management & Referral
]

CHAPTER_RE = re.compile(r"^Chapter\s+\d+$", re.IGNORECASE)
SECTION_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)?)\s+(.+)$")
FIGURE_RE = re.compile(r"^Figure\s+\d+\s*:", re.IGNORECASE)
PAGE_NUM_RE = re.compile(r"^\d{1,2}$")

# Fix known PDF extraction glitches in the NCVBDC PDF
GLITCH_FIXES = [
    ("\ufffd", "-"),
    ("ofAe.", "of Ae."),
    ("patientswith", "patients with"),
    ("atthe", "at the"),
    ("smallwater", "small water"),
    ("TumourNecrosis", "Tumour Necrosis"),
    ("responsiblefor", "responsible for"),
    ("cellularinjury", "cellular injury"),
    ("developmentof", "development of"),
]


def _fix_text(text):
    for bad, good in GLITCH_FIXES:
        text = text.replace(bad, good)
    return clean_text(text)


def extract_ncvbdc_paragraphs(pdf_path=NCVBDC_PDF_PATH, keep_pages=None):
    """Extract cleaned primary-care paragraphs and tables from the India NCVBDC 2023 PDF."""
    keep_pages = keep_pages or KEEP_NCVBDC_PAGES
    state = {"chapter": "Primary Care Dengue Support", "section": None}
    paragraphs, carried_header = [], None

    def add(text, printed_page, pdf_page, kind="text"):
        text = _fix_text(text)
        if text and len(text.split()) >= 6:
            paragraphs.append({
                "source_doc": "India NCVBDC 2023",
                "text": text,
                "kind": kind,
                "page": str(printed_page),
                "pdf_page": pdf_page,
                "chapter": state["chapter"],
                "question": "",
                "question_title": "",
                "section": state["section"] or "",
            })

    with pymupdf.open(pdf_path) as doc:
        for pdf_page in keep_pages:
            page = doc[pdf_page - 1]
            _, items, carried_header = read_page(page, carried_header)
            printed_page = pdf_page - 22  # PDF p.23 = printed p.1

            for _, kind, content in items:
                if kind == "table":
                    add("[Table] " + "\n".join(content), printed_page, pdf_page, kind="table")
                    continue
                buf = []
                for raw_line in content:
                    ln = _fix_text(raw_line)
                    if not ln:
                        if buf:
                            add(join_lines(buf), printed_page, pdf_page)
                            buf = []
                        continue
                    if CHAPTER_RE.match(ln) or PAGE_NUM_RE.match(ln) or FIGURE_RE.match(ln):
                        continue
                    sec = SECTION_RE.match(ln)
                    if sec and len(ln) < 90:
                        if buf:
                            add(join_lines(buf), printed_page, pdf_page)
                            buf = []
                        state["section"] = f"{sec.group(1)} {sec.group(2)}"
                        continue
                    buf.append(ln)
                if buf:
                    add(join_lines(buf), printed_page, pdf_page)
    return paragraphs


def make_ncvbdc_chunks(paragraphs, max_words=None, overlap_words=None, min_words=None):
    """Pack cleaned NCVBDC paragraphs using Denguide's exact chunk_words/overlap settings."""
    max_words = max_words or CONFIG["chunk_words"]
    overlap_words = CONFIG["overlap_words"] if overlap_words is None else overlap_words
    min_words = min_words or CONFIG["min_chunk_words"]

    groups, cur, key = [], [], None
    for p in paragraphs:
        k = (p["chapter"], p["section"])
        if k != key and cur:
            groups.append(cur)
            cur = []
        key = k
        cur.append(p)
    if cur:
        groups.append(cur)

    chunks = []
    for group in groups:
        sec = group[0]["section"] or group[0]["chapter"]
        header = f"Source: India NCVBDC 2023 (Supporting) | Section: {sec}"
        units = []
        for p in group:
            for piece in _split_long(p["text"], max_words):
                units.append((piece, p["page"]))

        body, pages, overlap = [], [], ""

        def flush():
            nonlocal body, pages, overlap
            text = "\n".join(body).strip()
            if len(text.split()) >= min_words:
                full = header + "\n" + (("... " + overlap + "\n") if overlap else "") + text
                chunks.append({
                    "chunk_id": f"ncvbdc_{len(chunks):04d}",
                    "source_doc": "India NCVBDC 2023",
                    "text": full,
                    "pages": ",".join(pages),
                    "page_start": pages[0],
                    "page_end": pages[-1],
                    "chapter": group[0]["chapter"],
                    "question": "",
                    "question_title": "",
                    "section": group[0]["section"],
                    "n_words": len(full.split()),
                })
                words = text.split()
                overlap = " ".join(words[-overlap_words:]) if overlap_words else ""
            body, pages = [], []

        for text, pg in units:
            if body and len(" ".join(body + [text]).split()) > max_words:
                flush()
            body.append(text)
            if pg not in pages:
                pages.append(pg)
        flush()
    return chunks


def build_combined_chunks():
    """Combine primary DOH CPG 2023 chunks (151) with cleaned supporting India NCVBDC 2023 chunks."""
    doh_chunks = make_chunks(extract_paragraphs())
    for c in doh_chunks:
        c["source_doc"] = "DOH CPG 2023"
    ncvbdc_chunks = make_ncvbdc_chunks(extract_ncvbdc_paragraphs())
    return doh_chunks + ncvbdc_chunks
