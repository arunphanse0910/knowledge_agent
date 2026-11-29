"""
DOCX extraction. Word documents have no "page" concept at the XML level
(pagination is a rendering-time detail), so we key chunks by section
(the nearest preceding heading) instead of page number - the citation
viewer shows the section name for DOCX sources and a page number for
PDFs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import docx


@dataclass
class ExtractedSection:
    section: str
    text: str
    order: int  # preserves document order for chunking


def extract_docx(file_path: str) -> List[ExtractedSection]:
    document = docx.Document(file_path)
    sections: List[ExtractedSection] = []

    current_heading = "Document Start"
    buffer: List[str] = []
    order = 0

    def flush():
        nonlocal buffer, order
        text = "\n".join(buffer).strip()
        if text:
            sections.append(ExtractedSection(section=current_heading, text=text, order=order))
            order += 1
        buffer = []

    for para in document.paragraphs:
        style = (para.style.name or "").lower()
        text = para.text.strip()
        if not text:
            continue
        if style.startswith("heading") or style == "title":
            flush()
            current_heading = text
        else:
            buffer.append(text)
    flush()

    # Tables: python-docx exposes body tables separately from paragraph flow.
    for t_index, table in enumerate(document.tables):
        rows_text = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            rows_text.append(" | ".join(cells))
        table_text = "\n".join(rows_text).strip()
        if table_text:
            sections.append(ExtractedSection(
                section=f"{current_heading} (table {t_index + 1})",
                text=table_text,
                order=order,
            ))
            order += 1

    return sections


def extract_docx_plain_text(file_path: str) -> str:
    """Convenience helper used by tests / quick previews."""
    return "\n\n".join(s.text for s in extract_docx(file_path))
