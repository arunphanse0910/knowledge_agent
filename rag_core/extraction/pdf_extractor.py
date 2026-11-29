"""
PDF extraction (Module 3 — OCR and Layout Processing).

Strategy per the blueprint:
    normal PDF  -> text extraction -> paragraphs/tables/headings
    scanned PDF -> page image -> OCR -> extracted text

We don't ask the caller to tell us which kind of PDF it is: each page is
inspected individually (a PDF can mix native and scanned pages), and any
page with too little extractable text is rasterised and OCR'd instead.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List

import pymupdf  # PyMuPDF ("import fitz" is the deprecated alias)
from PIL import Image

from rag_core.extraction.image_ocr import ocr_image

# A page with fewer than this many extracted characters is treated as a
# scan (photographed/printed page with no text layer) rather than native text.
MIN_NATIVE_CHARS_PER_PAGE = 20

# Render scanned pages at this DPI before handing them to Tesseract -
# too low and OCR accuracy drops sharply; too high and it's slow for no gain.
OCR_RENDER_DPI = 300


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed, matches what a human would cite
    text: str
    used_ocr: bool
    tables: List[List[List[str]]] = field(default_factory=list)


def extract_pdf(file_path: str) -> List[ExtractedPage]:
    """Extract text from every page of a PDF, falling back to OCR per-page."""
    pages: List[ExtractedPage] = []
    doc = pymupdf.open(file_path)
    try:
        for index in range(doc.page_count):
            page = doc[index]
            native_text = page.get_text("text").strip()
            tables = _extract_tables(page)

            if len(native_text) >= MIN_NATIVE_CHARS_PER_PAGE:
                pages.append(ExtractedPage(
                    page_number=index + 1,
                    text=native_text,
                    used_ocr=False,
                    tables=tables,
                ))
            else:
                # Likely a scanned/rasterised page - render and OCR it.
                pix = page.get_pixmap(dpi=OCR_RENDER_DPI)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr_text = ocr_image(image)
                pages.append(ExtractedPage(
                    page_number=index + 1,
                    text=ocr_text,
                    used_ocr=True,
                    tables=tables,
                ))
    finally:
        doc.close()
    return pages


def _extract_tables(page: "pymupdf.Page") -> List[List[List[str]]]:
    """Best-effort table extraction using PyMuPDF's built-in table finder."""
    try:
        finder = page.find_tables()
        return [tbl.extract() for tbl in finder.tables]
    except Exception:
        # Table-finding is a nice-to-have; never let it break ingestion.
        return []


def is_scanned_pdf(file_path: str, sample_pages: int = 3) -> bool:
    """Quick heuristic used by the upload UI to warn the admin / log provenance."""
    doc = pymupdf.open(file_path)
    try:
        n = min(sample_pages, doc.page_count)
        if n == 0:
            return False
        native_chars = sum(len(doc[i].get_text("text").strip()) for i in range(n))
        return native_chars < MIN_NATIVE_CHARS_PER_PAGE * n
    finally:
        doc.close()
