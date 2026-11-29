"""
Module 4 - Chunking.

We split on sentence boundaries and greedily pack sentences into chunks
up to a target size, rather than cutting mid-sentence at a fixed character
offset. This keeps citations readable (a citation never starts or ends
mid-sentence) at a small implementation cost.

"Tokens" are approximated as whitespace-delimited words * 1.3 (a common
rule of thumb for English text with a subword tokenizer). This avoids a
heavyweight tokenizer dependency; swap in `tiktoken` if you need exact
counts for a specific LLM's context budget - the chunk boundaries barely
move either way; it's an approximation.

The blueprint is explicit that the initial 500-800 token / 50-100 overlap
configuration should be tested and the result documented, not assumed
optimal - see evaluation/management/commands/run_evaluation.py, which can
re-chunk with different CHUNK_SIZE_TOKENS/CHUNK_OVERLAP_TOKENS values and
compare Recall@K.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from django.conf import settings

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])")


@dataclass
class Chunk:
    text: str
    order: int  # position within the source page/section, for stable ids


def _approx_tokens(text: str) -> int:
    words = len(text.split())
    return int(words * 1.3)


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    # Fall back to the whole blob as one "sentence" if regex splitting
    # yields nothing usable (e.g. OCR text with little punctuation).
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    return parts or [text]


def chunk_text(
    text: str,
    chunk_size_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> List[Chunk]:
    """Greedy sentence packing with trailing-sentence overlap between
    consecutive chunks, so a fact that lands on a chunk boundary is still
    retrievable from whichever side of the boundary the query is closer to.
    """
    chunk_size_tokens = chunk_size_tokens or getattr(settings, "CHUNK_SIZE_TOKENS", 650)
    overlap_tokens = overlap_tokens or getattr(settings, "CHUNK_OVERLAP_TOKENS", 80)

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    current: List[str] = []
    current_tokens = 0
    order = 0

    for sentence in sentences:
        sent_tokens = _approx_tokens(sentence)

        if current and current_tokens + sent_tokens > chunk_size_tokens:
            chunk_str = " ".join(current).strip()
            chunks.append(Chunk(text=chunk_str, order=order))
            order += 1

            # Build the overlap tail for the next chunk from the end of
            # this one, walking backwards until we hit overlap_tokens.
            overlap: List[str] = []
            overlap_count = 0
            for s in reversed(current):
                t = _approx_tokens(s)
                if overlap_count + t > overlap_tokens:
                    break
                overlap.insert(0, s)
                overlap_count += t
            current = overlap
            current_tokens = overlap_count

        current.append(sentence)
        current_tokens += sent_tokens

    if current:
        chunks.append(Chunk(text=" ".join(current).strip(), order=order))

    return [c for c in chunks if c.text]
