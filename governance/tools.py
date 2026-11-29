"""
Module 13 - Agent / Copilot Layer.

    Agent requests action -> Approval required -> Human approves -> Action executed -> Audit log

Three tiers, matching the blueprint's Allowed / Restricted split, but
Restricted is itself split in two here:

  ALLOWED_TOOLS            - execute immediately, still fully audit-logged
                              and still subject to rag_core/permissions.py
                              wherever they touch document content.
  APPROVABLE_RESTRICTED    - never execute on request; a PendingApproval
                              row is created instead, and only executes if
                              an admin approves it (governance/views.py).
  HARD_BLOCKED_TOOLS        - never executable by this agent, full stop.
                              No approval workflow exists for these
                              because none should: "execute arbitrary
                              code" and "access confidential HR data
                              outside the normal permission path" aren't
                              things a human approval click should be
                              able to unlock for an enterprise assistant.

This is deliberately a plain Python registry rather than a full agent
framework (LangGraph etc.) - see rag_core/llm_client.py's docstring for
the same "don't reach for infra you don't need on a laptop" reasoning.
The governance pattern (allow-list + approval gate + audit trail) is what
the blueprint is actually testing for; the orchestration library it runs
on is an implementation detail you can swap in without changing this
file's contract (execute_tool(user, tool_name, **kwargs) -> ToolResult).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from django.utils import timezone

from rag_core.guardrails import ALLOWED_TOOLS, RESTRICTED_TOOLS

APPROVABLE_RESTRICTED_TOOLS = {"delete_document", "modify_permissions"}
HARD_BLOCKED_TOOLS = RESTRICTED_TOOLS - APPROVABLE_RESTRICTED_TOOLS  # access_confidential_hr_data, execute_arbitrary_code


@dataclass
class ToolResult:
    status: str  # "executed" | "pending" | "denied" | "blocked" | "unknown"
    message: str
    approval_id: Optional[int] = None


# --- Allowed tool handlers -------------------------------------------------

def _tool_search_documents(user, query="", **_):
    from rag_core.hybrid_retrieval import hybrid_search
    candidates = hybrid_search(query, user, top_k=5)
    return f"Found {len(candidates)} permitted match(es) for query: {query!r}"


def _tool_retrieve_policy(user, document_id=None, **_):
    from documents.models import Document
    from rag_core.permissions import can_access
    doc = Document.objects.filter(id=document_id).first()
    if not doc:
        return "Document not found."
    if not can_access(user.role, doc.access_roles):
        return "Access denied: outside your role's permitted document categories."
    return f"Retrieved '{doc.title}' - {doc.chunk_count} chunks, status={doc.status}."


def _tool_summarize_document(user, document_id=None, **_):
    from documents.models import Document
    from rag_core.permissions import can_access
    from rag_core.llm_client import get_llm_client
    doc = Document.objects.filter(id=document_id).first()
    if not doc:
        return "Document not found."
    if not can_access(user.role, doc.access_roles):
        return "Access denied."
    text = "\n".join(doc.chunks.values_list("text", flat=True)[:8])
    if not text:
        return "Document has no processed content yet."
    llm = get_llm_client()
    return llm.generate(
        "Summarize the following enterprise document in 3-4 plain-language sentences.",
        text[:6000],
    )


def _tool_show_citation(user, chunk_id=None, **_):
    from documents.models import DocumentChunk
    from rag_core.permissions import can_access
    chunk = DocumentChunk.objects.filter(id=chunk_id).select_related("document").first()
    if not chunk:
        return "Citation not found."
    if not can_access(user.role, chunk.access_roles):
        return "Access denied."
    location = f"page {chunk.page}" if chunk.page else chunk.section
    return f"{chunk.document.title} ({location}): {chunk.text[:300]}"


def _tool_create_escalation_ticket(user, feedback_id=None, **_):
    from governance.models import EscalationTicket, Feedback
    feedback = Feedback.objects.filter(id=feedback_id).first()
    if not feedback:
        return "Feedback not found."
    ticket, created = EscalationTicket.objects.get_or_create(feedback=feedback)
    feedback.escalated = True
    feedback.save(update_fields=["escalated"])
    return f"Escalation ticket #{ticket.id} {'created' if created else 'already existed'}."


ALLOWED_TOOL_HANDLERS = {
    "search_documents": _tool_search_documents,
    "retrieve_policy": _tool_retrieve_policy,
    "summarize_document": _tool_summarize_document,
    "show_citation": _tool_show_citation,
    "create_escalation_ticket": _tool_create_escalation_ticket,
}


# --- Restricted tool handlers (only ever run via approve_and_execute) ------

def _tool_delete_document(user, document_id=None, **_):
    from documents.models import Document
    from rag_core import keyword_store
    from rag_core.vector_store import get_vector_store
    doc = Document.objects.filter(id=document_id).first()
    if not doc:
        return "Document not found."
    chunk_ids = list(doc.chunks.values_list("id", flat=True))
    get_vector_store().remove(chunk_ids)
    title = doc.title
    doc.delete()
    keyword_store.invalidate_keyword_index()
    return f"Deleted '{title}' and {len(chunk_ids)} chunk(s)."


def _tool_modify_permissions(user, document_id=None, access_roles=None, **_):
    from documents.models import Document
    doc = Document.objects.filter(id=document_id).first()
    if not doc:
        return "Document not found."
    doc.access_roles = access_roles or []
    doc.save(update_fields=["access_roles"])
    doc.chunks.all().update(access_roles=doc.access_roles)
    return f"Updated '{doc.title}' access_roles to {doc.access_roles}."


RESTRICTED_TOOL_HANDLERS = {
    "delete_document": _tool_delete_document,
    "modify_permissions": _tool_modify_permissions,
}


# --- Entry points ------------------------------------------------------

def execute_tool(user, tool_name: str, **kwargs) -> ToolResult:
    from governance.audit import log_action
    from governance.models import PendingApproval

    if tool_name in HARD_BLOCKED_TOOLS:
        log_action(user, "tool_call_blocked", resource=tool_name, result="blocked: not a permitted agent action", details=kwargs)
        return ToolResult(status="blocked", message=f"'{tool_name}' is not an action this agent can take, with or without approval.")

    if tool_name in ALLOWED_TOOLS:
        handler = ALLOWED_TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return ToolResult(status="unknown", message=f"No handler registered for '{tool_name}'.")
        message = handler(user, **kwargs)
        log_action(user, "tool_call", resource=tool_name, result="executed", details=kwargs)
        return ToolResult(status="executed", message=message)

    if tool_name in APPROVABLE_RESTRICTED_TOOLS:
        approval = PendingApproval.objects.create(
            requested_by=user,
            tool_name=tool_name,
            tool_args=kwargs,
        )

        log_action(
            user,
            "tool_call_pending",
            resource=tool_name,
            result=f"pending approval #{approval.id}",
            details=kwargs,
        )

        return ToolResult(
            status="pending",
            message=f"Approval required - request #{approval.id} created.",
            approval_id=approval.id,
        )
        log_action(user, "tool_call_pending", resource=tool_name, result=f"pending approval #{approval.id}", details=kwargs)
        return ToolResult(status="pending", message=f"Approval required - request #{approval.id} created.", approval_id=approval.id)

    log_action(user, "tool_call_unknown", resource=tool_name, result="unknown tool", details=kwargs)
    return ToolResult(status="unknown", message=f"Unknown tool: '{tool_name}'.")


def approve_and_execute(approval, reviewer) -> None:
    from governance.audit import log_action
    from governance.models import PendingApproval

    if approval.status != PendingApproval.Status.PENDING:
        return
    handler = RESTRICTED_TOOL_HANDLERS.get(approval.tool_name)
    try:
        result = handler(approval.requested_by, **approval.tool_args) if handler else "No handler implemented for this tool."
        approval.execution_result = str(result)
    except Exception as exc:  # noqa: BLE001
        approval.execution_result = f"Execution failed: {exc}"
    approval.status = PendingApproval.Status.APPROVED
    approval.reviewed_by = reviewer
    approval.reviewed_at = timezone.now()
    approval.save()
    log_action(reviewer, "approval_decision", resource=approval.tool_name, result=f"approved #{approval.id}")


def reject_approval(approval, reviewer, notes: str = "") -> None:
    from governance.audit import log_action
    from governance.models import PendingApproval

    approval.status = PendingApproval.Status.REJECTED
    approval.reviewed_by = reviewer
    approval.reviewed_at = timezone.now()
    approval.execution_result = notes
    approval.save()
    log_action(reviewer, "approval_decision", resource=approval.tool_name, result=f"rejected #{approval.id}")
