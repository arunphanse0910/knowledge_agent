"""
Keyword retrieval half of Module 6 (Hybrid Retrieval). BM25 is good at
exactly what the blueprint calls out: policy numbers, names, dates,
codes, exact terminology - the cases where semantic search's fuzziness
is a liability rather than a feature.

rank_bm25 keeps its corpus in memory (no incremental index format), so we
cache one BM25Okapi instance per process and rebuild it whenever the
chunk set changes (a document is processed or deleted). At the scale of
a student project's document set this rebuild is milliseconds, not a
real cost.
"""
from __future__ import annotations

import re
import threading
from typing import List, Sequence, Tuple

from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

_index = None
_index_chunk_ids: List[int] = []
_lock = threading.Lock()


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _build():
    """Pulls every chunk's text straight from the DB. Local import avoids
    a circular import at Django app-loading time (documents imports
    rag_core for processing; rag_core must not import documents at
    module scope)."""
    from documents.models import DocumentChunk

    global _index, _index_chunk_ids
    rows = list(DocumentChunk.objects.values_list("id", "text"))
    _index_chunk_ids = [r[0] for r in rows]
    tokenized_corpus = [tokenize(r[1]) for r in rows]
    _index = BM25Okapi(tokenized_corpus) if tokenized_corpus else None


def invalidate_keyword_index():
    """Call after any DocumentChunk create/delete so the next search
    rebuilds against current data."""
    global _index
    with _lock:
        _index = None


def search(query: str, k: int = 20, allowed_ids: Sequence[int] | None = None) -> List[Tuple[int, float]]:
    global _index
    with _lock:
        if _index is None:
            _build()
    if _index is None:
        return []

    scores = _index.get_scores(tokenize(query))
    allowed_set = set(allowed_ids) if allowed_ids is not None else None

    ranked = []
    for chunk_id, score in zip(_index_chunk_ids, scores):
        if score <= 0:
            continue
        if allowed_set is not None and chunk_id not in allowed_set:
            continue
        ranked.append((chunk_id, float(score)))

    ranked.sort(key=lambda pair: pair[1], reverse=True)
    return ranked[:k]
