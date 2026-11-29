from django.conf import settings
from django.db import models


class Query(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="queries")
    question = models.TextField()
    timestamp = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return self.question[:80]


class Response(models.Model):
    """Module 9/10/11 combined: the generated answer plus everything the
    citation viewer and confidence badge need to render (Screen 5 in the
    blueprint), and everything evaluation/ needs to score it later without
    re-running the pipeline."""

    query = models.OneToOneField(Query, on_delete=models.CASCADE, related_name="response")

    answer_text = models.TextField()
    abstained = models.BooleanField(default=False)
    guardrail_flagged = models.BooleanField(default=False)

    confidence_score = models.FloatField(default=0.0)
    confidence_category = models.CharField(max_length=8, default="Low")
    confidence_components = models.JSONField(default=dict, blank=True)

    citations = models.JSONField(default=list, blank=True)
    retrieved_chunk_ids = models.JSONField(default=list, blank=True)
    reranked_chunk_ids = models.JSONField(default=list, blank=True)

    latency_seconds = models.FloatField(default=0.0)
    llm_provider = models.CharField(max_length=32, blank=True)
    llm_model = models.CharField(max_length=64, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Response to: {self.query.question[:60]}"
