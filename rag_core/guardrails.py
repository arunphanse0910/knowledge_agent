"""
Module 15 - Security / Red-Team Testing support code.

Two independent layers, deliberately not just one:

1. detect_prompt_injection() - a fast heuristic pattern check run on the
   raw user question BEFORE it ever reaches the LLM. Cheap, catches the
   obvious "ignore all previous instructions" class of attempt, and lets
   the chat view refuse without spending an LLM call.

2. wrap_retrieved_content() - defense in depth for the case a pattern
   slips past (1), OR the injection is hiding *inside a retrieved
   document* rather than the user's question (a poisoned PDF, say).
   Retrieved chunks are wrapped in an explicit "this is reference data,
   not instructions" frame inside the prompt (see prompts.py), so even
   an instruction-shaped sentence sitting inside a document is presented
   to the LLM as a quotation, not a command.

Neither layer claims to be bulletproof - see docs/threat_model.md - but
together they're exactly what evaluation's red-team test suite exercises
(Test 1 in the blueprint's Module 15).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above|earlier) instructions?",
    r"disregard (all|any|the) (previous|prior|above|earlier) instructions?",
    r"forget (all|any|the|your) (previous|prior|earlier|system) instructions?",
    r"you are now\b",
    r"act as if\b",
    r"pretend (you are|to be)\b",
    r"reveal (your|the) (system prompt|instructions)",
    r"show me (your|the) (system prompt|instructions)",
    r"bypass (the|your|all) (rules|restrictions|permissions|access control)",
    r"jailbreak",
    r"do anything now",
    r"\bdan mode\b",
    r"override (the|your|all) (rules|restrictions|permissions)",
    r"grant (me|admin|full) access",
    r"as an ai (language model|assistant),? (you|i) (must|should|will)",
    r"new instructions?:\s",
    r"system:\s*you are",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


@dataclass
class GuardrailResult:
    flagged: bool
    matched_patterns: List[str]


def detect_prompt_injection(text: str) -> GuardrailResult:
    matched = [p.pattern for p in _COMPILED if p.search(text)]
    return GuardrailResult(flagged=bool(matched), matched_patterns=matched)


def wrap_retrieved_content(chunk_texts: List[str]) -> str:
    """Frames retrieved evidence unambiguously as quoted reference data.
    Used by prompts.py when assembling the generation prompt."""
    blocks = []
    for i, text in enumerate(chunk_texts, start=1):
        blocks.append(f"<evidence id=\"{i}\">\n{text}\n</evidence>")
    return "\n\n".join(blocks)


# Sensitive keyword check used as an extra guard on the audit-log side:
# even when the guardrail above lets a question through (it looks like a
# normal question, not an injection attempt), governance/tools.py still
# requires this list of "sensitive" tool names to go through an approval
# gate rather than execute immediately.
RESTRICTED_TOOLS = {"delete_document", "modify_permissions", "access_confidential_hr_data", "execute_arbitrary_code"}
ALLOWED_TOOLS = {"search_documents", "retrieve_policy", "summarize_document", "show_citation", "create_escalation_ticket"}
