from django.conf import settings
from django.db import models


class AuditLog(models.Model):
    """Module 14 - Audit Logging. One row per meaningful system action:
    logins, uploads, processing, every question asked (with the
    permission decision and citation validity), tool calls, and approval
    decisions. This is the evidence trail the blueprint's viva prep
    (Section 37) and security dossier both lean on."""

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True)
    action = models.CharField(max_length=64)
    resource = models.CharField(max_length=255, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)
    result = models.CharField(max_length=255, blank=True)
    details = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-timestamp"]

    def __str__(self):
        return f"[{self.timestamp:%Y-%m-%d %H:%M}] {self.user}: {self.action} -> {self.result}"


class Feedback(models.Model):
    """Module 12 - Feedback & Escalation."""

    class Reason(models.TextChoices):
        WRONG_ANSWER = "wrong_answer", "Wrong answer"
        MISSING_INFO = "missing_info", "Missing information"
        WRONG_CITATION = "wrong_citation", "Wrong citation"
        UNAUTHORIZED_INFO = "unauthorized_info", "Unauthorized information"
        OTHER = "other", "Other"

    response = models.ForeignKey("chat.Response", on_delete=models.CASCADE, related_name="feedback_entries")
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE)
    is_positive = models.BooleanField()
    reason = models.CharField(max_length=32, choices=Reason.choices, blank=True)
    comment = models.TextField(blank=True)
    escalated = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{'👍' if self.is_positive else '👎'} on response #{self.response_id}"


class EscalationTicket(models.Model):
    class Status(models.TextChoices):
        OPEN = "open", "Open"
        RESOLVED = "resolved", "Resolved"

    feedback = models.OneToOneField(Feedback, on_delete=models.CASCADE, related_name="ticket")
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.OPEN)
    created_at = models.DateTimeField(auto_now_add=True)
    resolved_at = models.DateTimeField(null=True, blank=True)
    resolution_notes = models.TextField(blank=True)

    def __str__(self):
        return f"Escalation #{self.id} ({self.status})"


class PendingApproval(models.Model):
    """Module 13 - Agent / Copilot Layer, approval gate. A restricted
    tool call (see rag_core/guardrails.RESTRICTED_TOOLS) is written here
    with status=pending instead of executing immediately; only an admin
    approving it via governance:approvals actually runs the tool - see
    governance/tools.py."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"

    requested_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="requested_approvals")
    tool_name = models.CharField(max_length=64)
    tool_args = models.JSONField(default=dict, blank=True)
    status = models.CharField(max_length=16, choices=Status.choices, default=Status.PENDING)
    reviewed_by = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="reviewed_approvals")
    created_at = models.DateTimeField(auto_now_add=True)
    reviewed_at = models.DateTimeField(null=True, blank=True)
    execution_result = models.TextField(blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.tool_name} requested by {self.requested_by} ({self.status})"
