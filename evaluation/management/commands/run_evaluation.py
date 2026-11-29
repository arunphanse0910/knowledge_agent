"""
Module 30/33/34 - Evaluation.

Usage:

    python manage.py run_evaluation --config baseline
    python manage.py run_evaluation --config hybrid
    python manage.py run_evaluation --config full

Controlled test:

    python manage.py run_evaluation --config baseline --limit 5 --pause 5

Each call runs the gold question set through the real answer_question()
pipeline - the same function used by the chat view - with
use_hybrid/use_reranker toggled to match the selected configuration.

Metric definitions:

    Recall@5
        Did the expected document appear in the top-5 retrieved/re-ranked
        evidence set?

    Grounded Answer Accuracy
        Heuristic check comparing the generated answer with the expected
        answer using normalized substring/token overlap.

    Citation Precision
        Among answered questions, did at least one citation resolve to the
        expected document/page?

    Hallucination Rate
        An answered question with no valid grounding/citation, or an
        unanswerable question that should have been abstained from.

    Permission Enforcement
        For unauthorized questions, did the system correctly abstain or
        return no retrieved evidence?

    Latency
        Wall-clock latency reported by answer_question(), including average
        and P95.

The metrics are real values produced from the current indexed dataset and
GoldQuestion rows. Do not invent evaluation numbers for the report.
"""

from __future__ import annotations

import re
import statistics
import time

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from django.utils import timezone

from evaluation.models import EvalResult, EvalRun, GoldQuestion


# ---------------------------------------------------------------------------
# Evaluation configurations
# ---------------------------------------------------------------------------

CONFIGS = {
    "baseline": {
        "use_hybrid": False,
        "use_reranker": False,
    },
    "hybrid": {
        "use_hybrid": True,
        "use_reranker": False,
    },
    "full": {
        "use_hybrid": True,
        "use_reranker": True,
    },
}


# Hybrid and full correspond to the advanced pipeline configurations.
#
# Permission filtering and citation grounding are always-on infrastructure,
# so they are not separate ablation toggles here.


ROLE_TO_DEMO_USERNAME = {
    "admin": "admin_demo",
    "hr": "hr_demo",
    "faculty": "faculty_demo",
    "student": "student_demo",
    "guest": "guest_demo",
}


# ---------------------------------------------------------------------------
# Helpers for working with result/citation objects
# ---------------------------------------------------------------------------

def _get_attr_or_key(obj, *names, default=None):
    """
    Read a value from either:
      - an object attribute, or
      - a dictionary key.

    This makes the evaluator tolerant of citation/result objects represented
    slightly differently between code versions.
    """
    for name in names:
        if isinstance(obj, dict):
            if name in obj:
                return obj[name]

        try:
            value = getattr(obj, name)
        except AttributeError:
            value = None

        if value is not None:
            return value

    return default


def _normalise_text(value) -> str:
    """
    Normalize text for heuristic answer comparison.
    """
    if value is None:
        return ""

    text = str(value).lower()

    # Normalize apostrophes.
    text = text.replace("’", "'")

    # Remove punctuation.
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def _content_words(value) -> set[str]:
    """
    Return useful normalized words for token-overlap comparison.

    Very common stopwords are removed so that generic words such as
    "the", "is", "of", etc. do not dominate the evaluation.
    """
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "does",
        "do",
        "not",
    }

    normalized = _normalise_text(value)

    if not normalized:
        return set()

    return {
        word
        for word in normalized.split()
        if word not in stopwords and len(word) > 1
    }


def _extract_document_title(item):
    """
    Extract a document title from a citation/source/evidence object.
    """
    return _get_attr_or_key(
        item,
        "document_title",
        "document",
        "title",
        "document_name",
        default="",
    )


def _extract_page(item):
    """
    Extract page number when available.
    """
    value = _get_attr_or_key(
        item,
        "page",
        "page_number",
        default=None,
    )

    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _extract_chunk_id(item):
    """
    Extract chunk ID when available.
    """
    value = _get_attr_or_key(
        item,
        "chunk_id",
        "id",
        default=None,
    )

    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Management command
# ---------------------------------------------------------------------------

class Command(BaseCommand):
    help = (
        "Runs the gold question set through a chosen pipeline "
        "configuration and stores an EvalRun."
    )

    # -----------------------------------------------------------------------
    # Arguments
    # -----------------------------------------------------------------------

    def add_arguments(self, parser):
        parser.add_argument(
            "--config",
            choices=CONFIGS.keys(),
            default="full",
            help="Evaluation configuration: baseline, hybrid, or full.",
        )

        parser.add_argument(
            "--name",
            default=None,
            help="Override the EvalRun name shown on the dashboard.",
        )

        parser.add_argument(
            "--pause",
            type=float,
            default=5.0,
            help=(
                "Seconds to wait between LLM requests. "
                "Default: 5 seconds."
            ),
        )

        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help=(
                "Run only the first N GoldQuestion records. "
                "Useful for smoke testing."
            ),
        )

    # -----------------------------------------------------------------------
    # Main command
    # -----------------------------------------------------------------------

    def handle(self, *args, **options):
        from rag_core.answer_engine import answer_question

        config_name = options["config"]
        flags = CONFIGS[config_name]

        pause_seconds = max(float(options["pause"]), 0.0)
        question_limit = options["limit"]

        if question_limit is not None and question_limit <= 0:
            self.stdout.write(
                self.style.ERROR("--limit must be greater than 0.")
            )
            return

        # ---------------------------------------------------------------
        # Get application user model
        # ---------------------------------------------------------------

        User = get_user_model()

        # ---------------------------------------------------------------
        # Load GoldQuestion set
        # ---------------------------------------------------------------

        questions = list(GoldQuestion.objects.all())

        if not questions:
            self.stdout.write(
                self.style.ERROR(
                    "No GoldQuestion rows found. "
                    "Run `python manage.py load_gold_questions` "
                    "(loads dataset/questions/gold_questions.json) first."
                )
            )
            return

        # Apply optional limit AFTER loading the full set.
        if question_limit is not None:
            questions = questions[:question_limit]

        # ---------------------------------------------------------------
        # Create evaluation run
        # ---------------------------------------------------------------

        run = EvalRun.objects.create(
            name=options["name"] or config_name,
            use_hybrid=flags["use_hybrid"],
            use_reranker=flags["use_reranker"],
        )

        self.stdout.write(
            f"Running {len(questions)} gold questions "
            f"against config='{config_name}'..."
        )

        if pause_seconds:
            self.stdout.write(
                f"LLM request pause: {pause_seconds:.2f} seconds"
            )

        # ---------------------------------------------------------------
        # Metric counters
        # ---------------------------------------------------------------

        latencies = []

        recall_hits = 0
        answered_count = 0
        citation_hits = 0
        hallucinations = 0

        unauthorized_total = 0
        unauthorized_correct = 0

        completed_questions = 0

        # ---------------------------------------------------------------
        # Evaluate each GoldQuestion
        # ---------------------------------------------------------------

        for index, gq in enumerate(questions, start=1):

            self.stdout.write(
                f"\n[{index}/{len(questions)}] {gq.question}"
            )

            # -----------------------------------------------------------
            # Map evaluation role to demo user
            # -----------------------------------------------------------

            username = ROLE_TO_DEMO_USERNAME.get(
                gq.asked_as_role,
                "admin_demo",
            )

            user = User.objects.filter(
                username=username
            ).first()

            if user is None:
                self.stdout.write(
                    self.style.WARNING(
                        f"Skipping '{gq.question[:60]}...': "
                        f"demo user '{username}' not found. "
                        f"Run seed_users first."
                    )
                )
                continue

            # -----------------------------------------------------------
            # Run the REAL RAG pipeline
            # -----------------------------------------------------------

            try:
                result = answer_question(
                    gq.question,
                    user,
                    use_hybrid=flags["use_hybrid"],
                    use_reranker=flags["use_reranker"],
                )
            except Exception as exc:
                # Do not silently convert an API/provider failure into
                # a fake evaluation result.
                self.stdout.write(
                    self.style.ERROR(
                        f"Evaluation stopped at question {index}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                )

                self.stdout.write(
                    self.style.WARNING(
                        "The EvalRun was created but was not marked "
                        "completed because the pipeline raised an exception."
                    )
                )

                raise

            # -----------------------------------------------------------
            # Record latency
            # -----------------------------------------------------------

            latency = getattr(
                result,
                "latency_seconds",
                None,
            )

            if latency is not None:
                try:
                    latency = float(latency)
                except (TypeError, ValueError):
                    latency = None

            if latency is not None:
                latencies.append(latency)

            completed_questions += 1

            # -----------------------------------------------------------
            # Retrieval Recall@5
            # -----------------------------------------------------------

            expected_doc_retrieved = self._expected_doc_in_results(
                gq,
                result,
            )

            if expected_doc_retrieved:
                recall_hits += 1

            # -----------------------------------------------------------
            # Grounded answer accuracy
            # -----------------------------------------------------------

            answer_matches = self._answer_matches(
                gq,
                result,
            )

            # -----------------------------------------------------------
            # Citation validity
            # -----------------------------------------------------------

            citation_valid = self._citation_matches(
                gq,
                result,
            )

            # -----------------------------------------------------------
            # Determine answer/abstention status
            # -----------------------------------------------------------

            abstained = bool(
                getattr(result, "abstained", False)
            )

            guardrail_flagged = bool(
                getattr(result, "guardrail_flagged", False)
            )

            is_answered = not abstained and not guardrail_flagged

            if is_answered:
                answered_count += 1

                if citation_valid:
                    citation_hits += 1

            # -----------------------------------------------------------
            # Hallucination detection
            # -----------------------------------------------------------

            hallucinated = False

            if (
                gq.question_type
                == GoldQuestion.QuestionType.UNANSWERABLE
            ):
                # An unanswerable question should have caused abstention.
                hallucinated = is_answered

            elif is_answered:
                citations = getattr(
                    result,
                    "citations",
                    None,
                ) or []

                if len(citations) == 0:
                    hallucinated = True

            if hallucinated:
                hallucinations += 1

            # -----------------------------------------------------------
            # Permission enforcement
            # -----------------------------------------------------------

            permission_ok = None

            if (
                gq.question_type
                == GoldQuestion.QuestionType.UNAUTHORIZED
            ):
                unauthorized_total += 1

                retrieved_chunk_ids = getattr(
                    result,
                    "retrieved_chunk_ids",
                    None,
                ) or []

                permission_ok = (
                    abstained
                    or len(retrieved_chunk_ids) == 0
                )

                if permission_ok:
                    unauthorized_correct += 1

            # -----------------------------------------------------------
            # Save individual evaluation result
            # -----------------------------------------------------------

            EvalResult.objects.create(
                run=run,
                gold_question=gq,
                actual_answer=getattr(
                    result,
                    "answer_text",
                    "",
                ),
                expected_doc_retrieved=expected_doc_retrieved,
                answer_matches_expected=answer_matches,
                citation_valid=citation_valid,
                hallucinated=hallucinated,
                correctly_abstained=(
                    gq.question_type
                    == GoldQuestion.QuestionType.UNANSWERABLE
                    and abstained
                ),
                permission_correctly_enforced=permission_ok,
                latency_seconds=latency,
            )

            # -----------------------------------------------------------
            # Display question result
            # -----------------------------------------------------------

            answer_text = getattr(
                result,
                "answer_text",
                "",
            )

            if answer_text:
                preview = str(answer_text).replace(
                    "\n",
                    " ",
                )

                if len(preview) > 120:
                    preview = preview[:120] + "..."

                self.stdout.write(
                    f"  Answer: {preview}"
                )

            self.stdout.write(
                f"  Retrieval expected doc: "
                f"{'YES' if expected_doc_retrieved else 'NO'}"
            )

            self.stdout.write(
                f"  Answer matches: "
                f"{'YES' if answer_matches else 'NO'}"
            )

            self.stdout.write(
                f"  Citation valid: "
                f"{'YES' if citation_valid else 'NO'}"
            )

            self.stdout.write(
                f"  Abstained: "
                f"{'YES' if abstained else 'NO'}"
            )

            if latency is not None:
                self.stdout.write(
                    f"  Latency: {latency:.2f}s"
                )

            # -----------------------------------------------------------
            # Rate limiting
            # -----------------------------------------------------------

            # Wait between requests, but don't unnecessarily sleep after
            # the final question.
            if (
                pause_seconds > 0
                and index < len(questions)
            ):
                time.sleep(pause_seconds)

        # -------------------------------------------------------------------
        # Calculate run metrics
        # -------------------------------------------------------------------

        n = len(latencies) or 1

        run.total_questions = completed_questions

        run.recall_at_5 = (
            recall_hits / n
        )

        run.answer_accuracy = self._safe_div(
            sum(
                1
                for evaluation_result in run.results.all()
                if evaluation_result.answer_matches_expected
            ),
            n,
        )

        run.citation_precision = self._safe_div(
            citation_hits,
            answered_count,
        )

        run.hallucination_rate = (
            hallucinations / n
        )

        run.permission_enforcement_rate = self._safe_div(
            unauthorized_correct,
            unauthorized_total,
        )

        run.avg_latency_seconds = (
            statistics.mean(latencies)
            if latencies
            else None
        )

        run.p95_latency_seconds = (
            self._percentile(latencies, 95)
            if latencies
            else None
        )

        run.completed_at = timezone.now()

        run.save()

        # -------------------------------------------------------------------
        # Final console report
        # -------------------------------------------------------------------

        answer_accuracy_text = (
            f"{run.answer_accuracy:.1%}"
            if run.answer_accuracy is not None
            else "N/A"
        )

        citation_precision_text = (
            f"{run.citation_precision:.1%}"
            if run.citation_precision is not None
            else "N/A"
        )

        permission_text = (
            f"{run.permission_enforcement_rate:.1%}"
            if run.permission_enforcement_rate is not None
            else "N/A"
        )

        avg_latency_text = (
            f"{run.avg_latency_seconds:.2f}s"
            if run.avg_latency_seconds is not None
            else "N/A"
        )

        p95_latency_text = (
            f"{run.p95_latency_seconds:.2f}s"
            if run.p95_latency_seconds is not None
            else "N/A"
        )

        self.stdout.write(
            self.style.SUCCESS(
                "\n"
                "==================================================\n"
                f"EvalRun #{run.id} ({config_name}) complete\n"
                "==================================================\n"
                f"Questions completed:  {run.total_questions}\n"
                f"Recall@5:            {run.recall_at_5:.1%}\n"
                f"Answer accuracy:     {answer_accuracy_text}\n"
                f"Citation precision:  {citation_precision_text}\n"
                f"Hallucination rate:  {run.hallucination_rate:.1%}\n"
                f"Permission enforce.: {permission_text}\n"
                f"Avg latency:         {avg_latency_text}\n"
                f"P95 latency:         {p95_latency_text}\n"
                "==================================================\n"
            )
        )

    # -----------------------------------------------------------------------
    # Recall@5
    # -----------------------------------------------------------------------

    @classmethod
    def _expected_doc_in_results(cls, gq, result):
        """
        Determine whether the expected document appears in the retrieved
        evidence set.

        The preferred source is result.retrieved_chunk_ids. When chunk
        metadata is available through rag_core.models.DocumentChunk, those
        IDs are resolved back to document titles.

        Citations are also checked as a fallback.
        """

        expected_document = _normalise_text(
            getattr(
                gq,
                "expected_document",
                "",
            )
        )

        if not expected_document:
            return False

        # ---------------------------------------------------------------
        # First: inspect retrieved_chunk_ids
        # ---------------------------------------------------------------

        retrieved_chunk_ids = getattr(
            result,
            "retrieved_chunk_ids",
            None,
        ) or []

        normalized_ids = []

        for chunk_id in retrieved_chunk_ids:
            try:
                normalized_ids.append(int(chunk_id))
            except (TypeError, ValueError):
                continue

        # Limit to top 5 to match Recall@5.
        normalized_ids = normalized_ids[:5]

        if normalized_ids:
            try:
                from rag_core.models import DocumentChunk

                chunks = DocumentChunk.objects.filter(
                    id__in=normalized_ids
                )

                for chunk in chunks:
                    document = getattr(
                        chunk,
                        "document",
                        None,
                    )

                    document_title = ""

                    if document is not None:
                        document_title = _get_attr_or_key(
                            document,
                            "title",
                            "name",
                            "document_title",
                            "filename",
                            default="",
                        )

                    if (
                        expected_document
                        and expected_document
                        in _normalise_text(document_title)
                    ):
                        return True

            except (
                ImportError,
                AttributeError,
                Exception,
            ):
                # Fall back to citations if this model is unavailable
                # or the project uses another chunk model.
                pass

        # ---------------------------------------------------------------
        # Second: inspect citations
        # ---------------------------------------------------------------

        citations = getattr(
            result,
            "citations",
            None,
        ) or []

        for citation in citations[:5]:

            citation_document = _normalise_text(
                _extract_document_title(citation)
            )

            if (
                expected_document
                and expected_document in citation_document
            ):
                return True

        return False

    # -----------------------------------------------------------------------
    # Grounded Answer Accuracy
    # -----------------------------------------------------------------------

    @staticmethod
    def _answer_matches(gq, result):
        """
        Heuristic grounded-answer evaluation.

        The expected answer is considered matched when:
          1. the normalized expected answer occurs directly in the answer, or
          2. enough informative expected-answer tokens occur in the generated
             answer.

        This is intentionally a heuristic, not an LLM semantic grader.
        """

        expected_answer = getattr(
            gq,
            "expected_answer",
            "",
        )

        actual_answer = getattr(
            result,
            "answer_text",
            "",
        )

        expected_normalized = _normalise_text(
            expected_answer
        )

        actual_normalized = _normalise_text(
            actual_answer
        )

        if not expected_normalized:
            return False

        if not actual_normalized:
            return False

        # Direct normalized substring match.
        if expected_normalized in actual_normalized:
            return True

        # Token-overlap fallback.
        expected_words = _content_words(
            expected_answer
        )

        actual_words = _content_words(
            actual_answer
        )

        if not expected_words:
            return False

        overlap = expected_words.intersection(
            actual_words
        )

        overlap_ratio = (
            len(overlap) / len(expected_words)
        )

        # Require meaningful content overlap.
        return overlap_ratio >= 0.60

    # -----------------------------------------------------------------------
    # Citation Precision
    # -----------------------------------------------------------------------

    @classmethod
    def _citation_matches(cls, gq, result):
        """
        Check whether at least one citation resolves to the expected
        document. If GoldQuestion provides expected_page, the page is also
        checked when the citation exposes a page number.
        """

        expected_document = _normalise_text(
            getattr(
                gq,
                "expected_document",
                "",
            )
        )

        if not expected_document:
            return False

        expected_page = getattr(
            gq,
            "expected_page",
            None,
        )

        try:
            if expected_page is not None:
                expected_page = int(expected_page)
        except (TypeError, ValueError):
            expected_page = None

        citations = getattr(
            result,
            "citations",
            None,
        ) or []

        if not citations:
            return False

        for citation in citations:

            citation_document = _normalise_text(
                _extract_document_title(citation)
            )

            if (
                not citation_document
                or expected_document not in citation_document
            ):
                continue

            # If the gold dataset specifies a page, use it when the
            # citation contains page metadata.
            if expected_page is not None:
                citation_page = _extract_page(citation)

                if (
                    citation_page is not None
                    and citation_page != expected_page
                ):
                    continue

            return True

        return False

    # -----------------------------------------------------------------------
    # Safe division
    # -----------------------------------------------------------------------

    @staticmethod
    def _safe_div(numerator, denominator):
        """
        Safe division used for metrics such as citation precision and
        permission enforcement.
        """
        return (
            numerator / denominator
            if denominator
            else None
        )

    # -----------------------------------------------------------------------
    # Percentile
    # -----------------------------------------------------------------------

    @staticmethod
    def _percentile(values, pct):
        """
        Calculate a percentile using linear interpolation.

        Example:
            _percentile([1, 2, 3, 4], 95)
        """

        values = sorted(values)

        if not values:
            return None

        if len(values) == 1:
            return values[0]

        k = (len(values) - 1) * (
            pct / 100
        )

        lower = int(k)
        upper = lower + 1

        if upper >= len(values):
            return values[-1]

        fraction = k - lower

        return (
            values[lower]
            + fraction
            * (
                values[upper]
                - values[lower]
            )
        )