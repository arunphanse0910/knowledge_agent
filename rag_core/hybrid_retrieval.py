"""
Module 6 - Hybrid Retrieval, wired together with Module 8's permission
filter sitting in front of it (not after it):

    Query
      -> permission filter (allowed_chunk_ids)
      -> semantic search (FAISS)  \\
      -> keyword search   (BM25)  / -> fusion -> reranker (rag_core/reranker.py)

Fusion uses Reciprocal Rank Fusion (RRF) rather than a weighted score
average: semantic similarity and BM25 scores live on different, not
easily comparable scales, and RRF sidesteps that by fusing on *rank*
instead of raw score. It also needs no tuning weight, which is one less
number to justify in the viva.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from django.conf import settings

RRF_K = 60  # standard RRF damping constant from the original paper


@dataclass
class RetrievalCandidate:
    chunk_id: int
    semantic_score: float | None
    keyword_score: float | None
    fused_score: float


def _rrf_scores(ranked_ids: List[int]) -> dict:
    return {chunk_id: 1.0 / (RRF_K + rank) for rank, chunk_id in enumerate(ranked_ids, start=1)}


def hybrid_search(query: str, user, top_k: int | None = None) -> List[RetrievalCandidate]:
    from rag_core import keyword_store, permissions
    from rag_core.embeddings import embed_query
    from rag_core.vector_store import get_vector_store

    top_k = top_k or getattr(settings, "RETRIEVAL_TOP_K", 20)

    # 1. Permission filter FIRST - unauthorized chunks never enter either
    #    search engine's candidate set, let alone the LLM's context.
    allowed_ids = permissions.allowed_chunk_ids(user)
    if not allowed_ids:
        return []

    # 2. Semantic search.
    query_vector = embed_query(query)
    semantic_hits = get_vector_store().search(query_vector, k=top_k, allowed_ids=allowed_ids)
    semantic_scores = {cid: score for cid, score in semantic_hits}
    semantic_rank_ids = [cid for cid, _ in semantic_hits]

    # 3. Keyword search.
    keyword_hits = keyword_store.search(query, k=top_k, allowed_ids=allowed_ids)
    keyword_scores = {cid: score for cid, score in keyword_hits}
    keyword_rank_ids = [cid for cid, _ in keyword_hits]

    # 4. Reciprocal rank fusion.
    rrf_semantic = _rrf_scores(semantic_rank_ids)
    rrf_keyword = _rrf_scores(keyword_rank_ids)

    all_ids = set(rrf_semantic) | set(rrf_keyword)
    candidates = []
    for chunk_id in all_ids:
        fused = rrf_semantic.get(chunk_id, 0.0) + rrf_keyword.get(chunk_id, 0.0)
        candidates.append(RetrievalCandidate(
            chunk_id=chunk_id,
            semantic_score=semantic_scores.get(chunk_id),
            keyword_score=keyword_scores.get(chunk_id),
            fused_score=fused,
        ))

    candidates.sort(key=lambda c: c.fused_score, reverse=True)
    return candidates[:top_k]


def semantic_only_search(query: str, user, top_k: int | None = None) -> List[RetrievalCandidate]:
    """Vector-only retrieval with no BM25, no reranker. This is the
    project's documented BASELINE (blueprint Section 34 / Phase 3) -
    evaluation/management/commands/run_evaluation.py compares this
    against the full hybrid+reranker+permission system on the gold
    question set. Permission filtering still applies here: a baseline
    that leaks unauthorized documents isn't a fair academic baseline,
    it's a security bug.
    """
    from rag_core import permissions
    from rag_core.embeddings import embed_query
    from rag_core.vector_store import get_vector_store

    top_k = top_k or getattr(settings, "RETRIEVAL_TOP_K", 20)
    allowed_ids = permissions.allowed_chunk_ids(user)
    if not allowed_ids:
        return []

    query_vector = embed_query(query)
    hits = get_vector_store().search(query_vector, k=top_k, allowed_ids=allowed_ids)
    return [
        RetrievalCandidate(chunk_id=cid, semantic_score=score, keyword_score=None, fused_score=score)
        for cid, score in hits
    ]
