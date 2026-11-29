"""
Module 11 - Confidence Estimation.

The blueprint is explicit: don't blindly surface the LLM's own token
probabilities as "confidence" - build a system-level score from
retrieval/generation signals instead. It lists four signals; this is a
straightforward weighted combination of exactly those four, with weights
that are a documented starting point, not a tuned result:

    Retrieval relevance   (top fused/semantic score, normalised 0-1)
    Reranker score         (top cross-encoder score, squashed to 0-1)
    Citation coverage      (citations.citation_coverage, already 0-1)
    Answer-evidence similarity (cosine sim between answer & top evidence)

The blueprint's own caution applies directly here too: "These thresholds
should be validated experimentally rather than presented as scientifically
universal." evaluation/ is where that validation happens - see
docs/evaluation.md for the intended protocol (sweep the weights/thresholds
against the gold set's known-answerable vs. known-unanswerable questions
and report precision/recall of the High/Medium/Low bands, rather than
assuming the numbers below are correct).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

WEIGHTS = {
    "retrieval": 0.25,
    "rerank": 0.30,
    "citation_coverage": 0.25,
    "answer_evidence_similarity": 0.20,
}

HIGH_THRESHOLD = 85
MEDIUM_THRESHOLD = 60


@dataclass
class ConfidenceResult:
    score: float  # 0-100
    category: str  # "High" / "Medium" / "Low"
    components: dict


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def compute_confidence(
    retrieval_score: float | None,
    rerank_score: float | None,
    citation_coverage_value: float,
    answer_evidence_similarity: float | None,
) -> ConfidenceResult:
    # Semantic/fused retrieval scores from vector_store are already ~[0,1]
    # (cosine similarity of normalised vectors); clamp defensively.
    retrieval_component = max(0.0, min(1.0, retrieval_score or 0.0))

    # Cross-encoder logits are unbounded, so squash through a sigmoid
    # rather than assume a fixed range.
    rerank_component = _sigmoid(rerank_score) if rerank_score is not None else 0.0

    citation_component = max(0.0, min(1.0, citation_coverage_value))

    similarity_component = max(0.0, min(1.0, answer_evidence_similarity or 0.0))

    weighted = (
        WEIGHTS["retrieval"] * retrieval_component
        + WEIGHTS["rerank"] * rerank_component
        + WEIGHTS["citation_coverage"] * citation_component
        + WEIGHTS["answer_evidence_similarity"] * similarity_component
    )
    score = round(weighted * 100, 1)

    if score >= HIGH_THRESHOLD:
        category = "High"
    elif score >= MEDIUM_THRESHOLD:
        category = "Medium"
    else:
        category = "Low"

    return ConfidenceResult(
        score=score,
        category=category,
        components={
            "retrieval": round(retrieval_component, 3),
            "rerank": round(rerank_component, 3),
            "citation_coverage": round(citation_component, 3),
            "answer_evidence_similarity": round(similarity_component, 3),
        },
    )
