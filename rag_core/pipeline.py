"""
Orchestrates Modules 3-5 (OCR/layout -> chunking -> embeddings) for a
single uploaded Document, in the order the blueprint's Section 3 flow
diagram lays out:

    Document Processing -> OCR/Layout Parser -> Chunking + Metadata -> Embedding Generation

documents/views.py calls process_document() synchronously right after
upload (fine at student-project scale / demo purposes); swapping this
for a Celery task later is a one-line change at the call site, not a
rewrite of this module.
"""
from __future__ import annotations

import logging
import os

from django.conf import settings

logger = logging.getLogger("rag_core.pipeline")


class ProcessingError(Exception):
    pass


def process_document(document) -> int:
    """Extracts, chunks, embeds, and indexes one Document. Returns the
    number of chunks created. Idempotent: re-processing a document first
    deletes its existing chunks and vectors, so re-running after a fix is
    safe rather than duplicating everything.
    """
    from documents.models import DocumentChunk
    from rag_core import keyword_store
    from rag_core.chunking import chunk_text
    from rag_core.embeddings import embed_texts
    from rag_core.vector_store import get_vector_store

    document.status = document.Status.PROCESSING
    document.save(update_fields=["status"])

    try:
        sections = _extract(document)

        # Re-processing: drop old chunks/vectors for this document first.
        old_ids = list(document.chunks.values_list("id", flat=True))
        if old_ids:
            get_vector_store().remove(old_ids)
            document.chunks.all().delete()

        chunk_rows = []
        for section_label, page_number, used_ocr, text in sections:
            for c in chunk_text(text):
                chunk_rows.append(DocumentChunk(
                    document=document,
                    page=page_number,
                    section=section_label,
                    text=c.text,
                    used_ocr=used_ocr,
                    access_roles=document.access_roles,
                ))

        if not chunk_rows:
            document.status = document.Status.FAILED
            document.processing_error = "No extractable text found in this document."
            document.save(update_fields=["status", "processing_error"])
            return 0

        DocumentChunk.objects.bulk_create(chunk_rows)

        # Embed + index in one batch call (much faster than per-chunk).
        created_chunks = list(document.chunks.all())
        vectors = embed_texts([c.text for c in created_chunks])
        get_vector_store().add([c.id for c in created_chunks], vectors)

        keyword_store.invalidate_keyword_index()

        document.status = document.Status.READY
        document.processing_error = ""
        document.chunk_count = len(created_chunks)
        document.save(update_fields=["status", "processing_error", "chunk_count"])

        logger.info("Processed document %s: %d chunks", document.id, len(created_chunks))
        return len(created_chunks)

    except Exception as exc:  # noqa: BLE001 - we want to record ANY failure on the row
        logger.exception("Failed to process document %s", document.id)
        document.status = document.Status.FAILED
        document.processing_error = str(exc)[:2000]
        document.save(update_fields=["status", "processing_error"])
        raise ProcessingError(str(exc)) from exc


def _extract(document):
    """Returns a list of (section_label, page_number_or_None, used_ocr, text) tuples."""
    from rag_core.extraction.docx_extractor import extract_docx
    from rag_core.extraction.image_ocr import ocr_image
    from rag_core.extraction.pdf_extractor import extract_pdf

    path = document.file.path
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        pages = extract_pdf(path)
        return [(f"Page {p.page_number}", p.page_number, p.used_ocr, p.text) for p in pages if p.text.strip()]

    if ext == ".docx":
        sections = extract_docx(path)
        return [(s.section, None, False, s.text) for s in sections if s.text.strip()]

    if ext in (".png", ".jpg", ".jpeg"):
        text = ocr_image(path)
        return [("Scanned Image", None, True, text)] if text.strip() else []

    raise ProcessingError(f"Unsupported file type: {ext}")
