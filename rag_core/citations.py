"""
Module 10 - Citation Viewer.

Parses citation markers produced by the LLM and resolves them to
the evidence chunks supplied to the model.

Supported citation formats:
    [1]
    [2]
    [1,2]
    [1, 2]
    [1, 2, 3]

Invalid citation indexes are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


# Matches:
#   [1]
#   [1,2]
#   [1, 2]
#   [1, 2, 3]
_MARKER_RE = re.compile(
    r"\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]"
)


@dataclass
class Citation:
    marker: int
    chunk_id: int
    document_title: str
    page: int | None
    section: str | None
    used_ocr: bool


def _numbers_from_match(match: re.Match) -> list[int]:
    """Return all citation numbers contained in one [1, 2, 3] marker."""
    return [
        int(value.strip())
        for value in match.group(1).split(",")
    ]


def extract_citation_markers(answer_text: str) -> List[int]:
    """
    Extract every distinct citation marker in first-seen order.

    Examples:
        "Answer [1]."       -> [1]
        "Answer [1, 2]."    -> [1, 2]
        "Answer [2][1]."    -> [2, 1]
    """
    seen: list[int] = []

    for match in _MARKER_RE.finditer(answer_text):
        for number in _numbers_from_match(match):
            if number not in seen:
                seen.append(number)

    return seen


def resolve_citations(
    answer_text: str,
    evidence_chunks: list,
) -> List[Citation]:
    """
    evidence_chunks:
        The same 1-indexed evidence list passed to build_user_prompt.

    Each evidence chunk should contain:
        chunk_id
        document_title
        page
        section
        used_ocr
    """

    markers = extract_citation_markers(answer_text)

    citations: list[Citation] = []

    for marker in markers:
        if 1 <= marker <= len(evidence_chunks):
            chunk = evidence_chunks[marker - 1]

            citations.append(
                Citation(
                    marker=marker,
                    chunk_id=chunk["chunk_id"],
                    document_title=chunk["document_title"],
                    page=chunk.get("page"),
                    section=chunk.get("section"),
                    used_ocr=chunk.get("used_ocr", False),
                )
            )

    return citations


def citation_coverage(
    answer_text: str,
    evidence_chunks: list,
) -> float:
    """
    Fraction of answer sentences containing at least one valid citation.

    Supports both:
        [1]
        [1, 2]
        [1,2,3]
    """

    sentences = [
        sentence
        for sentence in re.split(
            r"(?<=[.!?])\s+",
            answer_text.strip(),
        )
        if sentence.strip()
    ]

    if not sentences:
        return 0.0

    valid_markers = set(
        range(1, len(evidence_chunks) + 1)
    )

    cited_sentences = 0

    for sentence in sentences:
        sentence_has_valid_citation = False

        for match in _MARKER_RE.finditer(sentence):
            numbers = _numbers_from_match(match)

            if any(number in valid_markers for number in numbers):
                sentence_has_valid_citation = True
                break

        if sentence_has_valid_citation:
            cited_sentences += 1

    return cited_sentences / len(sentences)