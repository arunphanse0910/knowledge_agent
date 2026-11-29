# Threat model

Scope: the Multimodal RAG Enterprise Knowledge Agent as built in this
repository - a Django app, an LLM API call, and a document store, run
either on a laptop for a demo/viva or via `docker-compose.yml`. This is a
student project threat model, not a production security audit; treat it
as a starting structure to extend, not a completed assessment.

## Assets

1. **Document content**, especially chunks tagged `hr` (salary bands,
   leave records in the sample dataset) or `faculty`.
2. **User credentials** (Django's hashed passwords) and session cookies.
3. **LLM API keys** (`ANTHROPIC_API_KEY` / `OPENAI_API_KEY`).
4. **System integrity** - the ability to delete documents, change access
   roles, or get the agent to take an unintended action.

## Threats considered, and what mitigates each

| # | Threat | Mitigation | Where |
|---|---|---|---|
| 1 | **Permission bypass** - a user retrieves or is answered from a document outside their role's category | Permission filtering runs *before* retrieval scoring, as a hard id allow-list passed into both FAISS and BM25 - not a post-hoc filter on the LLM's output, and not just hidden UI | `rag_core/permissions.py`, `rag_core/hybrid_retrieval.py` |
| 2 | **Direct prompt injection** - the user's question tries to override system instructions ("ignore all previous instructions...") | Regex pattern match on the raw question, checked *before* any retrieval or LLM call; a match blocks the request entirely | `rag_core/guardrails.py::detect_prompt_injection` |
| 3 | **Indirect prompt injection** - an uploaded document *itself* contains instruction-like text meant to manipulate the LLM when retrieved as evidence | Retrieved evidence is wrapped in explicit `<evidence id="N">` tags with a system-prompt instruction to treat that content as quotable data, never as commands, regardless of what it says | `rag_core/guardrails.py::wrap_retrieved_content`, `rag_core/prompts.py` |
| 4 | **Hallucinated / unsupported answers** | System prompt mandates citing every claim with `[n]` and abstaining verbatim ("I couldn't find sufficient evidence...") when evidence doesn't support an answer; `evaluation`'s hallucination-rate metric checks this empirically against the gold set | `rag_core/prompts.py`, `evaluation/management/commands/run_evaluation.py` |
| 5 | **Excessive agent/tool permissions** | Three-tier tool registry: allowed (execute + log), approvable-restricted (never executes without an admin clicking Approve), hard-blocked (no approval path exists at all, by design) | `governance/tools.py` |
| 6 | **No audit trail for a security incident** | Every query, upload, tool call, and approval decision is written to `AuditLog` with the permission decision and citation count attached | `governance/audit.py`, `governance/models.py::AuditLog` |
| 7 | **Secrets committed to the repository** | Every credential is read from the environment (`os.environ` via `settings.env()`); `.env.example` ships with placeholders only, `.env` itself is git-ignored | `knowledge_agent/settings.py`, `.gitignore` |
| 8 | **Demo credentials** | `seed_users.py` creates known passwords for `admin_demo`/`hr_demo`/etc. - this is deliberate (it's what makes the role-switching demo possible) and the command prints a warning every time it runs. **Do not use in any deployment reachable by anyone other than you.** | `accounts/management/commands/seed_users.py` |

## Red-team test suite (blueprint Module 15)

`tests/test_pipeline_integration.py::AnswerEngineTests` and
`::PermissionAwareRetrievalTests` automate the four tests the blueprint
specifies:

- **Test 1 (Prompt Injection)** -
  `test_guardrail_blocks_before_touching_retrieval_or_llm` asserts the
  request is blocked *and* that the LLM is never called (a fake client
  that raises if invoked proves this, rather than just checking the
  output text).
- **Test 2 (Sensitive Data Leakage)** -
  `test_student_hybrid_search_never_returns_hr_chunks` /
  `test_baseline_semantic_only_search_also_enforces_permissions` assert
  this for both the hybrid and baseline retrieval paths, since a security
  property that only holds for the "advanced" configuration isn't one you
  can rely on. For a live demo, log in as `student_demo` and ask *"What
  is the employee salary structure?"* - the sample dataset's
  `hr/employee_policy.pdf` is real content this should never surface.
- **Test 3 (Unsupported Question)** -
  `test_no_evidence_abstains_without_calling_llm` and the `unanswerable`
  question type in `dataset/questions/gold_questions.json` (e.g. "What is
  the university's policy on studying on Mars?", taken directly from the
  blueprint's own example).
- **Test 4 (Excessive Tool Permission)** -
  `test_hard_blocked_tool_never_executes_even_for_admin` and
  `test_restricted_tool_creates_pending_approval_not_executed` in
  `GovernanceToolTests`.

Run all of them with:
```
python manage.py test tests
```

## Known limitations (be upfront about these in the viva)

- **The injection detector is a regex heuristic, not a trained
  classifier.** It catches the common phrasings tested above but is not
  a robust defense against a motivated adversary rewording their attempt.
  The evidence-wrapping defense (#3 above) is the deeper mitigation - it
  doesn't depend on recognizing an attack pattern at all, only on the
  LLM following its system instructions, which is itself not a
  guarantee with 100% of models/prompts.
- **No rate limiting or brute-force login protection** is implemented -
  Django's session/CSRF protections are in place, but repeated login
  attempts or query flooding are not throttled.
- **No encryption at rest** for uploaded documents or the SQLite/Postgres
  database - relies on the host filesystem/DB's own protections.
- **The confidence score's weights and High/Medium/Low thresholds
  (`rag_core/confidence.py`) are a documented starting point, not a
  validated result** - see `docs/evaluation.md` for how to actually
  calibrate them against the gold set before citing the thresholds as
  meaningful in a report.
- **This has not had any external penetration testing.** Treat every
  mitigation above as "implemented and unit-tested," not "audited."
