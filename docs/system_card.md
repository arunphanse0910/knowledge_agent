# System card - Multimodal RAG Enterprise Knowledge Agent

*Fill in the bracketed sections with your actual results before
submission - the structure and the factual claims about how the system
is built are accurate as shipped; the evaluation numbers are not
pre-filled anywhere in this repo and must come from your own
`run_evaluation` runs (see `docs/evaluation.md`).*

## Overview

A permission-aware retrieval-augmented generation system that answers
questions over an organization's PDF/DOCX/scanned-image documents, with
every factual claim cited to a specific document and page/section, and
document access restricted by the asking user's role
(student/faculty/hr/admin/guest).

## Intended use

- Answering policy/procedure questions from institutional documents an
  organization has explicitly uploaded and tagged with access roles.
- Academic demonstration of citation-grounded, permission-aware RAG
  architecture (this is a capstone project prototype, not a vetted
  production system - see `docs/threat_model.md`'s limitations section).

## Out of scope / not suitable for

- Any deployment handling real confidential data without a proper
  security review beyond `docs/threat_model.md`'s self-assessment.
- Legal, medical, or financial advice - the system answers only from
  whatever documents are indexed and has no domain-specific safety
  tuning beyond citation grounding and abstention.
- Any use where the demo credentials in `seed_users.py` remain active
  and reachable by untrusted users.

## Data

The shipped `dataset/` is entirely **synthetic** - invented for this
project, not real policy documents from any institution. See
`documents/management/commands/seed_dataset.py` for exactly what's
generated and why the specific facts (75% attendance, salary bands,
etc.) were chosen to be internally consistent and citation-testable.
No real personal data is included anywhere in this repository.

## Models used

| Component | Model | Notes |
|---|---|---|
| Embeddings | `[EMBEDDING_MODEL_NAME, default sentence-transformers/all-MiniLM-L6-v2]` | off-the-shelf, not fine-tuned on this domain |
| Reranker | `[RERANKER_MODEL_NAME, default cross-encoder/ms-marco-MiniLM-L-6-v2]` | off-the-shelf |
| Generation | `[LLM_PROVIDER / model configured at evaluation time]` | see `rag_core/llm_client.py` |

## Evaluation results

*Paste your actual `EvalRun` numbers here after running
`run_evaluation --config baseline/hybrid/full` with a real LLM
provider configured - do not fill these in without running the command,
per the blueprint's explicit instruction not to invent evaluation
numbers.*

| System | Recall@5 | Answer accuracy | Citation precision | Hallucination rate | Avg latency |
|---|---|---|---|---|---|
| Baseline (vector-only) | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| Hybrid | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |
| Full system | `[ ]` | `[ ]` | `[ ]` | `[ ]` | `[ ]` |

## Known limitations

See `docs/threat_model.md` ("Known limitations") and `docs/evaluation.md`
(every metric's definition includes what it does and doesn't actually
verify) for the full, specific list - summarized:

- Confidence thresholds are a documented starting point, not a
  calibrated result, until you run the calibration pass described in
  `docs/evaluation.md`.
- Answer-accuracy and hallucination metrics are heuristic
  (token-overlap / citation-presence based), not semantic graders.
- The gold question set (24 questions) is a demonstration of the full
  evaluation protocol across all five question types, not yet at the
  blueprint's suggested 100-200 scale.
- Prompt-injection defense is regex + prompt-structure based, not a
  trained classifier.
- English-only: OCR (Tesseract `eng`), embeddings, and the LLM prompts
  all assume English-language source documents.

## Environmental / cost notes

Each query makes one embedding call (local, free), one reranker call
(local, free), and one LLM API call (external, billed per the configured
provider's pricing) - cost and latency scale with question volume
accordingly. `LLM_PROVIDER=none` (the default) makes no external calls
at all, at the cost of not actually generating real answers.
