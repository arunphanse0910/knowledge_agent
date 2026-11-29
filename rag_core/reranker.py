"""
Module 7 - Reranking.

The bi-encoder used for FAISS search embeds the query and each chunk
independently, which is fast but loses cross-attention between the two.
A cross-encoder reads (query, chunk) together and scores relevance
directly, which is much more accurate but too slow to run over an entire
corpus - so it only ever sees the ~20 candidates hybrid_retrieval already
narrowed things down to, and picks the strongest handful of those for
the LLM.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import List

from django.conf import settings

_model = None
_lock = threading.Lock()


@dataclass
class RerankedChunk:
    chunk_id: int
    rerank_score: float


def get_reranker():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import CrossEncoder
                model_name = getattr(settings, "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2")
                _model = CrossEncoder(model_name)
    return _model


def rerank(query: str, chunk_id_text_pairs: List[tuple], top_k: int | None = None) -> List[RerankedChunk]:
    """chunk_id_text_pairs: [(chunk_id, chunk_text), ...] - the candidate
    set from hybrid_retrieval, already permission-filtered."""
    top_k = top_k or getattr(settings, "RERANK_TOP_K", 5)
    if not chunk_id_text_pairs:
        return []

    model = get_reranker()
    pairs = [(query, text) for _, text in chunk_id_text_pairs]
    scores = model.predict(pairs)

    scored = [
        RerankedChunk(chunk_id=chunk_id, rerank_score=float(score))
        for (chunk_id, _), score in zip(chunk_id_text_pairs, scores)
    ]
    scored.sort(key=lambda c: c.rerank_score, reverse=True)
    return scored[:top_k]
