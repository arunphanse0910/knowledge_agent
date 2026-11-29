"""
Orchestrates the full query path in the order the blueprint's Section 3
flow diagram lays out:

    Query -> guardrail check -> Hybrid Retrieval -> Reranker
          -> (Permission Checking already happened inside Hybrid Retrieval)
          -> LLM Generator -> Answer + Confidence + Citations

chat/views.py calls answer_question() and is responsible for turning the
AnswerResult into a saved Query/Response pair and an AuditLog entry - kept
out of this module so rag_core has no dependency on the web layer and can
be unit- / eval-tested (evaluation/management/commands/run_evaluation.py)
without going through Django's request/response cycle at all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

ABSTENTION_TEXT = "I couldn't find sufficient evidence in the available documents."


@dataclass
class AnswerResult:
    answer_text: str
    citations: list
    confidence_score: float
    confidence_category: str
    confidence_components: dict
    abstained: bool
    guardrail_flagged: bool
    guardrail_patterns: List[str]
    retrieved_chunk_ids: List[int]
    reranked_chunk_ids: List[int]
    latency_seconds: float
    llm_provider: str
    llm_model: str
    permission_denied: bool = False
    error: Optional[str] = None
    evidence: list = field(default_factory=list)


def answer_question(question: str, user, use_hybrid: bool = True, use_reranker: bool = True) -> AnswerResult:
    """The single entrypoint both the chat view and the evaluation
    harness call. `use_hybrid`/`use_reranker` default to the full
    pipeline but can be switched off - that's exactly what lets
    evaluation reproduce the documented baseline (vector-only, no
    reranker) against the proposed system on identical code paths,
    rather than a separate baseline implementation that could quietly
    drift from what's actually shipped.
    """
    from rag_core import citations as citation_module
    from rag_core import confidence as confidence_module
    from rag_core import prompts
    from rag_core.embeddings import embed_texts
    from rag_core.guardrails import detect_prompt_injection
    from rag_core.hybrid_retrieval import hybrid_search, semantic_only_search
    from rag_core.llm_client import get_llm_client
    from rag_core.reranker import rerank as rerank_fn
    import numpy as np

    start = time.perf_counter()

    guardrail = detect_prompt_injection(question)
    if guardrail.flagged:
        return AnswerResult(
            answer_text="This request was blocked: it matches a known prompt-injection pattern and was not "
                         "sent to the language model. If you believe this is a mistake, please rephrase your question.",
            citations=[], confidence_score=0.0, confidence_category="Low", confidence_components={},
            abstained=True, guardrail_flagged=True, guardrail_patterns=guardrail.matched_patterns,
            retrieved_chunk_ids=[], reranked_chunk_ids=[], latency_seconds=time.perf_counter() - start,
            llm_provider="none", llm_model="none",
        )

    # --- Retrieval (permission filtering happens inside these calls) ---
    candidates = hybrid_search(question, user) if use_hybrid else semantic_only_search(question, user)

    if not candidates:
        return AnswerResult(
            answer_text=ABSTENTION_TEXT, citations=[], confidence_score=0.0, confidence_category="Low",
            confidence_components={}, abstained=True, guardrail_flagged=False, guardrail_patterns=[],
            retrieved_chunk_ids=[], reranked_chunk_ids=[], latency_seconds=time.perf_counter() - start,
            llm_provider="none", llm_model="none",
        )

    from documents.models import DocumentChunk
    chunk_map = {c.id: c for c in DocumentChunk.objects.select_related("document").filter(
        id__in=[c.chunk_id for c in candidates]
    )}
    retrieved_ids = [c.chunk_id for c in candidates if c.chunk_id in chunk_map]

    # --- Reranking ---
    if use_reranker:
        pairs = [(cid, chunk_map[cid].text) for cid in retrieved_ids]
        reranked = rerank_fn(question, pairs)
        top_score_for_confidence = reranked[0].rerank_score if reranked else None
        ordered_ids = [r.chunk_id for r in reranked]
    else:
        ordered_ids = retrieved_ids[:5]
        top_score_for_confidence = None

    if not ordered_ids:
        return AnswerResult(
            answer_text=ABSTENTION_TEXT, citations=[], confidence_score=0.0, confidence_category="Low",
            confidence_components={}, abstained=True, guardrail_flagged=False, guardrail_patterns=[],
            retrieved_chunk_ids=retrieved_ids, reranked_chunk_ids=[], latency_seconds=time.perf_counter() - start,
            llm_provider="none", llm_model="none",
        )

    top_retrieval_score = next((c.fused_score if use_hybrid else c.semantic_score
                                 for c in candidates if c.chunk_id == ordered_ids[0]), None)
    # fused_score (RRF) isn't a 0-1 similarity, so for the confidence
    # signal we use the semantic component specifically when available.
    top_semantic_for_confidence = next((c.semantic_score for c in candidates if c.chunk_id == ordered_ids[0]), None)

    # --- Build evidence list (1-indexed, matches [n] markers) ---
    evidence = []
    for cid in ordered_ids:
        chunk = chunk_map[cid]
        evidence.append({
            "chunk_id": chunk.id,
            "text": chunk.text,
            "document_title": chunk.document.title,
            "page": chunk.page,
            "section": chunk.section,
            "used_ocr": chunk.used_ocr,
        })

    # --- Generation ---
    llm = get_llm_client()
    system_prompt = prompts.SYSTEM_PROMPT
    user_prompt = prompts.build_user_prompt(question, evidence)
    answer_text = llm.generate(system_prompt, user_prompt)

    abstained = answer_text.strip().startswith("I couldn't find sufficient evidence")

    # --- Citations ---
    resolved_citations = citation_module.resolve_citations(answer_text, evidence) if not abstained else []
    coverage = citation_module.citation_coverage(answer_text, evidence) if not abstained else 0.0

    # --- Answer-evidence similarity (for confidence) ---
    similarity = None
    if not abstained and evidence:
        try:
            vecs = embed_texts([answer_text, evidence[0]["text"]])
            similarity = float(np.dot(vecs[0], vecs[1]))  # vectors are pre-normalised
        except Exception:
            similarity = None

    confidence = confidence_module.compute_confidence(
        retrieval_score=top_semantic_for_confidence,
        rerank_score=top_score_for_confidence,
        citation_coverage_value=coverage,
        answer_evidence_similarity=similarity,
    )
    if abstained:
        confidence = confidence_module.ConfidenceResult(score=0.0, category="Low", components=confidence.components)

    return AnswerResult(
        answer_text=answer_text,
        citations=resolved_citations,
        confidence_score=confidence.score,
        confidence_category=confidence.category,
        confidence_components=confidence.components,
        abstained=abstained,
        guardrail_flagged=False,
        guardrail_patterns=[],
        retrieved_chunk_ids=retrieved_ids,
        reranked_chunk_ids=ordered_ids,
        latency_seconds=time.perf_counter() - start,
        llm_provider=llm.name,
        llm_model=llm.model,
        evidence=evidence,
    )
