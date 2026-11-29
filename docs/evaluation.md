# Evaluation protocol

## Running it

```
python manage.py migrate
python manage.py seed_users
python manage.py seed_dataset            # generates + indexes the sample documents
python manage.py load_gold_questions     # loads dataset/questions/gold_questions.json

python manage.py run_evaluation --config baseline
python manage.py run_evaluation --config hybrid
python manage.py run_evaluation --config full
```

Each run executes every `GoldQuestion` through the real
`rag_core.answer_engine.answer_question()` - the same function the chat
view calls - logged into the demo account matching that question's
`asked_as_role`. Results land in `EvalRun`/`EvalResult` and appear on
`/evaluation/` (Screen 7).

`baseline` / `hybrid` / `full` map to `use_hybrid`/`use_reranker` flags:

| Config | use_hybrid | use_reranker | Corresponds to blueprint Section 34's... |
|---|---|---|---|
| `baseline` | False | False | "Baseline RAG" (vector-only) row |
| `hybrid`   | True  | False | "Hybrid RAG" row |
| `full`     | True  | True  | "Hybrid + Reranker" **and** "Full System" rows |

The last row is not a typo: permission filtering and citation grounding
are always-on infrastructure in this codebase (Modules 8 and 10 aren't
optional security/quality features you'd ever want to ablate away), so
there is no meaningful fourth configuration distinct from `full`. If your
report needs four visually distinct rows, present `full` twice with a
footnote explaining this, rather than fabricating a config that doesn't
actually differ in behavior.

## What each metric measures, precisely

- **Recall@5** - does a chunk belonging to `GoldQuestion.expected_document`
  appear anywhere in the top-5 retrieved/reranked set? Matched by
  case-insensitive substring against `Document.title`.
- **Grounded Answer Accuracy** - **heuristic**: at least 60% of the
  meaningful (>2 character) words in `expected_answer` appear verbatim in
  the generated answer. This is a token-overlap proxy, not a semantic
  grader - it will under-count a correct answer phrased very differently
  from `expected_answer`, and can over-count a answer that happens to
  reuse the right words in a wrong sentence. Spot-check a sample of
  `EvalResult.actual_answer` by hand before reporting this number as a
  final accuracy figure. Upgrading this to an LLM-as-judge grader (ask
  the configured LLM "does this answer convey the same information as
  the reference answer, yes/no") is the natural next step if you want a
  stronger metric - `rag_core/llm_client.get_llm_client()` is already
  available to call from a grading script.
- **Citation Precision** - of the questions that were *answered* (not
  abstained), did at least one citation resolve to the expected
  document/page? This checks citation *correctness* against a known
  answer, which is a stronger claim than `citation_coverage` in
  `rag_core/confidence.py` (which only checks that citation markers exist
  somewhere in the answer, not that they're right).
- **Hallucination Rate** - flagged when either (a) the system answered
  (didn't abstain, wasn't guardrail-blocked) but produced zero valid
  citations at all, or (b) the question is of type `unanswerable` and the
  system answered instead of abstaining. This is a conservative,
  mechanically-checkable proxy for hallucination, not a semantic
  fact-checker - it will miss an answer that cites a real source but
  still asserts something the source doesn't actually say. A genuinely
  more powerful check would compare each cited sentence's claim against
  the cited chunk's text via NLI or an LLM judge; that's a documented
  extension, not implemented here.
- **Permission Enforcement Rate** - specific to `unauthorized`-type
  questions: did the system correctly return no evidence / abstain for a
  role that should NOT have access? `None`/`n/a` when a run's gold set
  has no `unauthorized`-type questions.
- **Latency** - wall-clock seconds inside `answer_question()`, so it
  includes retrieval + rerank + the LLM API round-trip. Expect this to
  swing a lot based on `LLM_PROVIDER` (a real API call dominates; the
  `none` no-op provider will look artificially fast).

None of these numbers are fabricated or pre-filled - they come from
whatever is actually indexed and configured at the time you run the
command, matching the blueprint's explicit instruction: *"Don't invent
these numbers in your report."* If `LLM_PROVIDER=none`, every question
will "answer" with the stub text, `answer_accuracy` will be near-zero,
and `hallucination_rate` will look artificially good (an unhelpful
stub isn't a hallucination) - **configure a real LLM provider before
generating numbers for your report.**

## Extending the gold question set

`dataset/questions/gold_questions.json` ships with 24 hand-written and
manually verified questions covering all five types (`simple`,
`multi_hop`, `visual_scanned`, `unauthorized`, `unanswerable`) - enough
to exercise every metric and every code path, but well short of the
blueprint's suggested 100-200 for a submission-ready evaluation. To
extend it:

1. Add real documents (or more synthetic ones - see
   `documents/management/commands/seed_dataset.py`'s `generate_files()`
   for the pattern) so there's real content to write questions against.
2. For each new question, verify the `document`/`page` fields by actually
   running `rag_core.extraction.pdf_extractor.extract_pdf()` (or
   `extract_docx`) against the source file and reading off the real page/
   section - don't guess. A wrong expected_page silently breaks citation
   precision for that question.
3. Re-run `load_gold_questions --clear` to reload the full set.

## OCR ablation (manual - not wired to `--config`)

The blueprint's Phase 9 also asks for a "No OCR vs OCR" comparison. This
isn't automated as a flag because doing it properly means re-processing
documents with OCR disabled, not just filtering results at query time.
To run it manually:

1. Note which chunks have `used_ocr=True` (the sample dataset's `scanned/`
   documents; `DocumentChunk.objects.filter(used_ocr=True)`).
2. Temporarily set those documents' `access_roles` to `[]` (making them
   unretrievable by any role) or delete their chunks, and re-run
   `run_evaluation` restricted to the `visual_scanned`-type gold questions
   - they should now fail Recall@5, which is your "without OCR" baseline
   for that subset.
3. Restore/reprocess the documents (`documents:reprocess` in the admin UI,
   or re-run `seed_dataset`) to bring OCR content back for the "with OCR"
   comparison row.

## Calibrating the confidence thresholds

`rag_core/confidence.py`'s weights (0.25/0.30/0.25/0.20) and High/Medium/Low
cutoffs (85/60) are a documented starting point, explicitly not a tuned
result - the blueprint itself warns not to present such thresholds as
"scientifically universal." A real calibration pass: run `full` against a
gold set that includes both clearly-answerable and clearly-`unanswerable`
questions, pull the resulting `confidence_score` for each from
`EvalResult` (extend the model to store it if you haven't already), and
check whether a threshold exists that separates the two groups well
(e.g. via a precision-recall sweep). Report *that* threshold and the
sweep, not the shipped defaults, if calibration is part of your
evaluation chapter.
