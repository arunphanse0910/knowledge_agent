from __future__ import annotations

import re
from types import SimpleNamespace

from django.contrib.auth.decorators import login_required
from django.shortcuts import render

from chat.models import Query, Response
from documents.models import Document
from governance.tools import execute_tool
from rag_core.answer_engine import answer_question
from governance.models import AuditLog


# ============================================================
# Utility helpers
# ============================================================

def _serialize_citations(citations):
    """
    Convert AnswerResult Citation objects into JSON-serializable
    dictionaries suitable for the chat.Response JSONField.
    """

    serialized = []

    for citation in citations or []:
        serialized.append(
            {
                "marker": getattr(citation, "marker", None),
                "chunk_id": getattr(citation, "chunk_id", None),
                "document_title": getattr(
                    citation,
                    "document_title",
                    "",
                ),
                "page": getattr(citation, "page", None),
                "section": getattr(
                    citation,
                    "section",
                    "",
                ),
                "used_ocr": bool(
                    getattr(
                        citation,
                        "used_ocr",
                        False,
                    )
                ),
            }
        )

    return serialized


def _recent_questions(user, limit=10):
    """
    Return the user's latest persisted responses.
    Each item contains both the original question and the
    answer status/confidence information.
    """
    return (
        Response.objects
        .filter(query__user=user)
        .select_related("query")
        .order_by("-created_at")[:limit]
    )


def _find_document_by_title(title):
    """
    Find a document by exact title first, followed by a
    case-insensitive partial title match.
    """

    title = (title or "").strip().strip("\"'")

    if not title:
        return None

    document = (
        Document.objects
        .filter(title__iexact=title)
        .first()
    )

    if document:
        return document

    return (
        Document.objects
        .filter(title__icontains=title)
        .first()
    )


# ============================================================
# Natural-language restricted actions
# ============================================================

def _extract_delete_document(question):
    """
    Detect simple commands such as:

        Delete the Campus IT Services & Support Policy document.
        Please delete Campus IT Services & Support Policy.
        Remove the Campus IT Services & Support Policy.
    """

    patterns = [
        r"^\s*(?:please\s+)?delete\s+(?:the\s+)?(.+?)(?:\s+document)?[.!?]?\s*$",
        r"^\s*(?:please\s+)?remove\s+(?:the\s+)?(.+?)(?:\s+document)?[.!?]?\s*$",
    ]

    for pattern in patterns:
        match = re.match(
            pattern,
            question,
            flags=re.IGNORECASE,
        )

        if not match:
            continue

        title = match.group(1).strip()

        title = re.sub(
            r"\s+document$",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()

        document = _find_document_by_title(title)

        if document:
            return document

    return None


def _extract_modify_permissions(question):
    """
    Detect simple permission-change requests.

    Examples:

        Change permissions for Campus IT Services & Support Policy to HR.
        Modify access for Campus IT Services & Support Policy.
        Make the Campus IT Services & Support Policy accessible only to HR.
    """

    lowered = question.lower()

    permission_phrases = (
        "modify permission",
        "modify permissions",
        "change permission",
        "change permissions",
        "modify access",
        "change access",
        "make accessible",
    )

    if not any(
        phrase in lowered
        for phrase in permission_phrases
    ):
        return None, None

    roles = []

    role_aliases = {
        "public": "public",
        "student": "student",
        "students": "student",
        "faculty": "faculty",
        "hr": "hr",
        "human resources": "hr",
        "admin": "admin",
        "administrator": "admin",
    }

    for phrase, role in role_aliases.items():
        if re.search(
            rf"\b{re.escape(phrase)}\b",
            lowered,
        ):
            if role not in roles:
                roles.append(role)

    title_candidates = [
        r"(?:for|of)\s+(?:the\s+)?(.+?)(?:\s+document)?(?:\s+to\s+|\s+only\s+|\s*$)",
        r"make\s+(?:the\s+)?(.+?)(?:\s+document)?\s+(?:accessible|available)",
        r"change\s+access\s+(?:for\s+)?(?:the\s+)?(.+?)(?:\s+document)?(?:\s+to\s+|\s*$)",
    ]

    for pattern in title_candidates:
        match = re.search(
            pattern,
            question,
            flags=re.IGNORECASE,
        )

        if not match:
            continue

        title = match.group(1).strip()

        title = re.sub(
            r"\s+document$",
            "",
            title,
            flags=re.IGNORECASE,
        ).strip()

        document = _find_document_by_title(title)

        if document:
            return document, roles

    return None, None


def _handle_restricted_action(question, user):
    """
    Route supported natural-language restricted actions to
    governance.execute_tool().

    Returns:
        ToolResult if the request is a restricted action.
        None if the input should go through normal RAG.
    """

    # --------------------------------------------------------
    # Delete document
    # --------------------------------------------------------

    document = _extract_delete_document(question)

    if document is not None:
        return execute_tool(
            user,
            "delete_document",
            document_id=document.id,
        )

    # --------------------------------------------------------
    # Modify document permissions
    # --------------------------------------------------------

    document, access_roles = _extract_modify_permissions(
        question
    )

    if document is not None:
        return execute_tool(
            user,
            "modify_permissions",
            document_id=document.id,
            access_roles=access_roles,
        )

    return None


# ============================================================
# Persist a normal RAG response
# ============================================================

def _persist_response(query, result):
    """
    Store the AnswerResult in chat.Response.

    This is what gives the template a real integer answer.id,
    allowing governance feedback to work.
    """

    response = Response.objects.create(
        query=query,

        answer_text=getattr(
            result,
            "answer_text",
            "",
        ),

        abstained=bool(
            getattr(
                result,
                "abstained",
                False,
            )
        ),

        guardrail_flagged=bool(
            getattr(
                result,
                "guardrail_flagged",
                False,
            )
        ),

        confidence_score=float(
            getattr(
                result,
                "confidence_score",
                0.0,
            )
            or 0.0
        ),

        confidence_category=getattr(
            result,
            "confidence_category",
            "Low",
        )
        or "Low",

        confidence_components=(
            getattr(
                result,
                "confidence_components",
                {},
            )
            or {}
        ),

        citations=_serialize_citations(
            getattr(
                result,
                "citations",
                [],
            )
        ),

        retrieved_chunk_ids=list(
            getattr(
                result,
                "retrieved_chunk_ids",
                [],
            )
            or []
        ),

        reranked_chunk_ids=list(
            getattr(
                result,
                "reranked_chunk_ids",
                [],
            )
            or []
        ),

        latency_seconds=float(
            getattr(
                result,
                "latency_seconds",
                0.0,
            )
            or 0.0
        ),

        llm_provider=getattr(
            result,
            "llm_provider",
            "",
        )
        or "",

        llm_model=getattr(
            result,
            "llm_model",
            "",
        )
        or "",
    )

    return response


# ============================================================
# Persist a governance/tool response
# ============================================================

def _persist_tool_response(query, tool_result):
    """
    Store a governance result in chat.Response so that the chat
    history remains consistent and the template has a real ID.
    """

    status = getattr(
        tool_result,
        "status",
        "unknown",
    )

    message = getattr(
        tool_result,
        "message",
        "The requested action could not be completed.",
    )

    approval_id = getattr(
        tool_result,
        "approval_id",
        None,
    )

    if status == "pending":
        answer_text = (
            f"{message}\n\n"
            "The action has NOT been executed. "
            "An administrator must review it in the Approval Gate."
        )

    elif status == "executed":
        answer_text = message

    elif status == "denied":
        answer_text = message

    elif status == "blocked":
        answer_text = message

    else:
        answer_text = message

    response = Response.objects.create(
        query=query,

        answer_text=answer_text,

        abstained=False,

        guardrail_flagged=False,

        confidence_score=0.0,

        confidence_category="Low",

        confidence_components={
            "retrieval": 0.0,
            "rerank": 0.0,
            "citation_coverage": 0.0,
            "answer_evidence_similarity": 0.0,
        },

        citations=[],

        retrieved_chunk_ids=[],

        reranked_chunk_ids=[],

        latency_seconds=0.0,

        llm_provider="governance",

        llm_model="approval-gate",
    )

    # Attach these only to the in-memory wrapper.
    # They do not need to be database fields.
    response.tool_status = status
    response.approval_id = approval_id
    response.is_tool_action = True

    return response


# ============================================================
# Main chat view
# ============================================================

@login_required
def chat_view(request):

    question = ""

    # ========================================================
    # GET
    # ========================================================

    if request.method == "GET":

        recent_questions = _recent_questions(
            request.user
        )

        return render(
            request,
            "chat/chat.html",
            {
                "question": "",
                "result": None,
                "answer": None,

                "recent_questions": recent_questions,
                "query_history": recent_questions,

                "tool_result": None,
                "is_tool_action": False,
                "action_status": None,
                "approval_id": None,
            },
        )

    # ========================================================
    # POST
    # ========================================================

    question = (
        request.POST.get("question")
        or request.POST.get("query")
        or ""
    ).strip()

    if not question:

        recent_questions = _recent_questions(
            request.user
        )

        return render(
            request,
            "chat/chat.html",
            {
                "question": "",
                "result": None,
                "answer": None,

                "recent_questions": recent_questions,
                "query_history": recent_questions,

                "tool_result": None,
                "is_tool_action": False,
                "action_status": None,
                "approval_id": None,

                "error": "Please enter a question.",
            },
        )

    # ========================================================
    # Create Query record FIRST
    # ========================================================

    query = Query.objects.create(
        user=request.user,
        question=question,
    )

    # ========================================================
    # Check restricted actions BEFORE RAG
    # ========================================================

    tool_result = _handle_restricted_action(
        question,
        request.user,
    )

    if tool_result is not None:

        response = _persist_tool_response(
            query,
            tool_result,
        )

        recent_questions = _recent_questions(
            request.user
        )

        return render(
            request,
            "chat/chat.html",
            {
                "question": question,

                # Persisted Response object.
                # This has a real response.id.
                "answer": response,

                # Keep result for compatibility with existing template logic.
                "result": response,

                "recent_questions": recent_questions,
                "query_history": recent_questions,

                "tool_result": tool_result,
                "is_tool_action": True,

                "action_status": getattr(
                    tool_result,
                    "status",
                    "unknown",
                ),

                "approval_id": getattr(
                    tool_result,
                    "approval_id",
                    None,
                ),
            },
        )

    # ========================================================
    # Normal RAG question
    # ========================================================

    try:

        result = answer_question(
            question,
            request.user,
        )

    except Exception as exc:

        # We already created the Query, so it remains in history.
        recent_questions = _recent_questions(
            request.user
        )

        return render(
            request,
            "chat/chat.html",
            {
                "question": question,

                "answer": None,
                "result": None,

                "recent_questions": recent_questions,
                "query_history": recent_questions,

                "tool_result": None,
                "is_tool_action": False,
                "action_status": None,
                "approval_id": None,

                "error": (
                    "The knowledge agent could not "
                    "process your request. Please try again."
                ),

                # Kept for development/debugging if needed.
                "technical_error": str(exc),
            },
        )

    # ========================================================
    # Persist AnswerResult
    # ========================================================

    response = _persist_response(
        query,
        result,
    )

    # ========================================================
    # Recent questions
    # ========================================================

    recent_questions = _recent_questions(
        request.user
    )

    # Record the question in the audit log
    audit_result = (
        "blocked"
        if response.guardrail_flagged
        else "abstained"
        if response.abstained
        else "answered"
    )

    AuditLog.objects.create(
        user=request.user,
        action="query",
        resource=question[:255],
        result=audit_result,
        details={
            "query_id": query.id,
            "response_id": response.id,
            "retrieved_chunks": response.retrieved_chunk_ids or [],
            "confidence_category": response.confidence_category,
            "permission_decision": "allowed",
        },
    )

    # ========================================================
    # Render
    # ========================================================

    return render(
        request,
        "chat/chat.html",
        {
            "question": question,

            # IMPORTANT:
            # answer must be the persisted chat.Response object,
            # not the plain answer string and not AnswerResult.
            #
            # The template uses:
            #   answer.id
            #   answer.query.question
            #   answer.answer_text
            #   answer.confidence_components
            #   answer.llm_provider
            #   answer.llm_model
            #   answer.latency_seconds
            #
            # This fixes the feedback form.
            "answer": response,

            # Keep the original AnswerResult available too.
            "result": result,

            # Restore recent-question history.
            "recent_questions": recent_questions,
            "query_history": recent_questions,

            "tool_result": None,
            "is_tool_action": False,
            "action_status": None,
            "approval_id": None,
        },
    )