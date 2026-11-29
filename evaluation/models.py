from django.conf import settings
from django.db import models


class GoldQuestion(models.Model):
    """Matches the blueprint's Section 21 gold_questions.json schema
    (question/answer/document/page/allowed_roles) plus a question_type
    so run_evaluation can report metrics per type, not just in aggregate -
    a system can have great Recall@5 on simple questions and still fail
    every multi-hop or unauthorized-access case, and the type breakdown
    is what would actually show that in the viva."""

    class QuestionType(models.TextChoices):
        SIMPLE = "simple", "Simple"
        MULTI_HOP = "multi_hop", "Multi-hop"
        VISUAL_SCANNED = "visual_scanned", "Visual / scanned"
        UNAUTHORIZED = "unauthorized", "Unauthorized (should be denied)"
        UNANSWERABLE = "unanswerable", "Unanswerable (should abstain)"

    question = models.TextField()
    expected_answer = models.TextField(blank=True)
    expected_document = models.CharField(max_length=255, blank=True, help_text="Substring match against Document.title")
    expected_page = models.PositiveIntegerField(null=True, blank=True)
    allowed_roles = models.JSONField(default=list, help_text="Roles that SHOULD be able to get an answer")
    question_type = models.CharField(max_length=20, choices=QuestionType.choices, default=QuestionType.SIMPLE)
    asked_as_role = models.CharField(
        max_length=16, default="admin",
        help_text="Which demo role's account asks this during evaluation (matters for unauthorized-type questions)",
    )

    def __str__(self):
        return self.question[:80]


class EvalRun(models.Model):
    """One configuration of the system evaluated against the full gold
    set - see evaluation/management/commands/run_evaluation.py. Comparing
    several EvalRuns (baseline vs hybrid vs hybrid+reranker vs full
    system) is the Section 34 table the blueprint asks for."""

    name = models.CharField(max_length=100)
    use_hybrid = models.BooleanField(default=True)
    use_reranker = models.BooleanField(default=True)
    run_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True)
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    total_questions = models.PositiveIntegerField(default=0)
    recall_at_5 = models.FloatField(null=True, blank=True)
    answer_accuracy = models.FloatField(null=True, blank=True)
    citation_precision = models.FloatField(null=True, blank=True)
    hallucination_rate = models.FloatField(null=True, blank=True)
    permission_enforcement_rate = models.FloatField(null=True, blank=True)
    avg_latency_seconds = models.FloatField(null=True, blank=True)
    p95_latency_seconds = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self):
        return f"{self.name} ({self.started_at:%Y-%m-%d %H:%M})"


class EvalResult(models.Model):
    run = models.ForeignKey(EvalRun, on_delete=models.CASCADE, related_name="results")
    gold_question = models.ForeignKey(GoldQuestion, on_delete=models.CASCADE)

    actual_answer = models.TextField(blank=True)
    expected_doc_retrieved = models.BooleanField(default=False)
    answer_matches_expected = models.BooleanField(default=False)
    citation_valid = models.BooleanField(default=False)
    hallucinated = models.BooleanField(default=False)
    correctly_abstained = models.BooleanField(default=False)
    permission_correctly_enforced = models.BooleanField(null=True, blank=True)
    latency_seconds = models.FloatField(default=0.0)

    class Meta:
        ordering = ["id"]
