from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from accounts.decorators import admin_required

from . import tools
from .models import AuditLog, Feedback, PendingApproval


@admin_required
def audit_log(request):
    logs = AuditLog.objects.select_related("user").all()[:200]
    return render(request, "governance/audit_log.html", {"logs": logs})


@admin_required
def approvals(request):
    pending = PendingApproval.objects.filter(status=PendingApproval.Status.PENDING).select_related("requested_by")
    decided = PendingApproval.objects.exclude(status=PendingApproval.Status.PENDING).select_related("requested_by", "reviewed_by")[:20]
    return render(request, "governance/approvals.html", {"pending": pending, "decided": decided})


@admin_required
@require_POST
def approve(request, pk):
    approval = get_object_or_404(PendingApproval, pk=pk)
    tools.approve_and_execute(approval, request.user)
    messages.success(request, f"Approved and executed: {approval.tool_name} (#{approval.id})")
    return redirect("governance:approvals")


@admin_required
@require_POST
def reject(request, pk):
    approval = get_object_or_404(PendingApproval, pk=pk)
    tools.reject_approval(approval, request.user, notes=request.POST.get("notes", ""))
    messages.info(request, f"Rejected: {approval.tool_name} (#{approval.id})")
    return redirect("governance:approvals")


@login_required
@require_POST
def submit_feedback(request, response_id):
    from chat.models import Response

    response = get_object_or_404(Response, pk=response_id)
    is_positive = request.POST.get("vote") == "up"
    reason = request.POST.get("reason", "")
    comment = request.POST.get("comment", "")

    feedback = Feedback.objects.create(
        response=response, user=request.user, is_positive=is_positive, reason=reason, comment=comment,
    )

    if not is_positive:
        tools.execute_tool(request.user, "create_escalation_ticket", feedback_id=feedback.id)

    messages.success(request, "Thanks - your feedback was recorded.")
    return redirect("chat:chat")
