# Architecture

## Request flow

```
Admin uploads a document (documents:upload, admin-only)
        |
        v
rag_core/pipeline.py process_document()
        |
        +--> rag_core/extraction/  (pdf_extractor / docx_extractor / image_ocr)
        |        per-page scanned-page detection -> OCR fallback automatically
        v
rag_core/chunking.py  (sentence-aware, ~650 tokens / 80 overlap, configurable)
        v
rag_core/embeddings.py  -> rag_core/vector_store.py (FAISS)
        v
rag_core/keyword_store.py (BM25) index invalidated, rebuilt lazily on next query


A user asks a question (chat:chat)
        |
        v
rag_core/guardrails.py  detect_prompt_injection() -- blocks obvious attempts
        |                 before any retrieval or LLM call happens
        v
rag_core/permissions.py  allowed_chunk_ids(user)  -- computed FIRST
        |
        v
rag_core/hybrid_retrieval.py  hybrid_search()
        |    semantic (FAISS, permission-filtered) -\
        |    keyword  (BM25,  permission-filtered) --+--> Reciprocal Rank Fusion
        v
rag_core/reranker.py  cross-encoder rerank -> top 5
        v
rag_core/prompts.py + rag_core/llm_client.py  grounded generation with [n] markers
        v
rag_core/citations.py  parse [n] markers -> resolved Citation objects
rag_core/confidence.py  composite score from retrieval/rerank/citation/similarity signals
        v
chat.Response saved; governance.AuditLog entry written
```

`rag_core/answer_engine.py`'s `answer_question()` is the single function that
runs this whole query-time path. `chat/views.py` calls it and is
responsible for turning the result into saved rows and an audit log entry;
`evaluation/management/commands/run_evaluation.py` calls the *exact same
function* with `use_hybrid`/`use_reranker` flags flipped to reproduce the
documented baseline - baseline and proposed system are one code path, not
two implementations that can drift apart.

## App boundaries

| App | Owns | Notably does NOT own |
|---|---|---|
| `accounts` | `User` model + `role`, login/logout, role-gating decorator | document permissions logic (that's `rag_core.permissions`, which reads `role` but lives in `rag_core` so it has no Django-app dependency either direction) |
| `documents` | `Document` / `DocumentChunk` models, upload form/view | extraction/chunking/embedding logic (delegated to `rag_core.pipeline`) |
| `rag_core` | the entire pipeline (extraction -> answer) as plain Python | any view/URL/template - it is imported BY the Django apps, never imports Django views itself |
| `chat` | `Query` / `Response` models, the Q&A view | retrieval/generation (delegated to `rag_core.answer_engine`) |
| `governance` | `AuditLog`, `Feedback`, `EscalationTicket`, `PendingApproval`, the tool registry | document/chat data (it references those models but is not referenced back by them, keeping the dependency graph acyclic) |
| `evaluation` | `GoldQuestion`, `EvalRun`, `EvalResult`, the eval harness | a second pipeline implementation - it calls `rag_core.answer_engine.answer_question()` directly |

`rag_core` modules use function-local imports (`from documents.models import
...` inside a function body, not at module top) specifically so `rag_core`
never needs Django's app registry to be ready at import time, and so
`documents` -> `rag_core` -> `documents` isn't a circular import at
module-load time. This is also what makes `rag_core` easy to unit-test
without spinning up views (see `tests/test_rag_core_units.py`).

## Key design decisions and why

- **FAISS, not Qdrant, by default.** The blueprint's own body text says
  "FAISS for a simpler academic prototype... Qdrant if you want a more
  production-style vector database" - for a laptop-run project with a few
  hundred chunks, a server process buys nothing. `rag_core/vector_store.py`
  exposes a 4-method interface (`add`/`search`/`save`/`load`) specifically
  so a `QdrantVectorStore` implementing the same contract is a drop-in
  swap, not a rewrite.
- **Reciprocal Rank Fusion, not a weighted score average**, to combine
  semantic and keyword results. Cosine similarity and BM25 scores live on
  incomparable scales; RRF fuses on rank instead, and needs no tuning
  weight to defend in a viva.
- **`access_roles` as a JSON list on `Document`/`DocumentChunk`, not a
  separate `document_permissions` join table** (the blueprint's Module 22
  sketch has one). This avoids a join - and backend-specific JSON
  array-overlap operators - on every single retrieval call, at the cost of
  needing to touch every chunk row to change one document's access later
  (`governance/tools.py`'s `modify_permissions` handler does exactly that
  update). Reasonable at this scale; revisit if the document count grows
  into the tens of thousands.
- **Permission filtering computed before retrieval, not after.** Both
  `hybrid_search()` and `semantic_only_search()` call
  `permissions.allowed_chunk_ids(user)` first and pass the result into
  FAISS/BM25 as a hard allow-list - an unauthorized chunk's *content*
  never reaches either search engine, let alone the LLM's context. See
  `tests/test_pipeline_integration.py::PermissionAwareRetrievalTests`,
  which asserts this for both the hybrid and the baseline path.
- **The agent layer is a plain Python tool registry
  (`governance/tools.py`), not LangGraph or a similar framework.** The
  governance *pattern* the blueprint asks for - allow-list, human
  approval gate for restricted actions, full audit trail - is what's
  being demonstrated; the orchestration library it runs on is an
  implementation detail. Swapping in a real agent framework later means
  replacing what calls `execute_tool()`, not rewriting the gate itself.
- **SQLite by default, Postgres via `DATABASE_URL`.** Every model was
  written to avoid SQLite-incompatible assumptions (e.g. permission
  filtering is done in Python rather than as a Postgres-only JSON
  array-overlap query) so the same code runs in both.

## What's intentionally NOT built

See the blueprint's own MVP / Advanced / Research-layer split - this
project fully implements MVP plus the Advanced-tier governance features
(agent allow-list, approval gates, audit log, evaluation dashboard). Not
implemented, and why:

- **OpenTelemetry / MLflow** - real observability/experiment-tracking
  infrastructure is valuable in production but adds operational surface
  area (a collector, a tracking server) that doesn't change what's being
  demonstrated academically. `rag_core/pipeline.py` and `answer_engine.py`
  already log every stage via Python's standard `logging` module as a
  lighter-weight stand-in - swapping the logger calls for OTel spans is a
  mechanical change if you need it later.
- **Kubernetes** - the blueprint's own advice: "You don't necessarily need
  Kubernetes for the college demo... can create unnecessary deployment
  problems." `docker-compose.yml` is the deployment tier actually built.
- **Automated OCR/no-OCR ablation** - `run_evaluation --config` toggles
  hybrid/reranker automatically; comparing with/without OCR content isn't
  wired to a flag. See `docs/evaluation.md` for how to do this manually
  against the sample dataset's scanned/ subset.
