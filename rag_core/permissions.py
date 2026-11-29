"""
Module 8 - Permission-Aware Retrieval.

The blueprint is explicit about *where* this check must live:

    "The system should not retrieve the HR document and then hide it."
    "This prevents unauthorized information from entering the LLM context."

So permission filtering happens BEFORE retrieval scoring, not as a
post-hoc filter on the LLM's answer and not just a hidden button in the
UI. hybrid_retrieval.py calls allowed_chunk_ids(user) first and passes
the result into both the BM25 and FAISS searches as a hard allow-list;
neither search engine ever sees a disallowed chunk's *content*, only
(optionally) that its id exists.

Role -> visible document categories (Module 1's table):
    Student -> student documents (+ public)
    Faculty -> faculty + student documents (+ public)
    HR      -> HR documents (+ public)
    Admin   -> all documents
    Guest   -> public documents only

A document/chunk's `access_roles` is the set of categories it was
tagged with at upload time (e.g. ["student", "faculty"] for a notice
relevant to both). A user can see a chunk if their role's visibility set
intersects that chunk's access_roles at all.
"""
from __future__ import annotations

from typing import Iterable, List

ROLE_VISIBILITY = {
    "admin": {"public", "student", "faculty", "hr"},
    "faculty": {"public", "student", "faculty"},
    "hr": {"public", "hr"},
    "student": {"public", "student"},
    "guest": {"public"},
}


def visible_categories_for(role: str) -> set:
    return ROLE_VISIBILITY.get(role, {"public"})


def can_access(role: str, access_roles: Iterable[str]) -> bool:
    return bool(visible_categories_for(role) & set(access_roles))


def allowed_chunk_ids(user) -> List[int]:
    """All DocumentChunk ids the given user is permitted to see, across
    every processed document. Computed in Python rather than as a DB
    array-overlap query so the same logic works identically on SQLite
    (dev/default) and Postgres (production) without backend-specific
    JSON operators - see documents/models.py for why access_roles is a
    plain JSONField list rather than a many-to-many.
    """
    from documents.models import DocumentChunk

    role = getattr(user, "role", "guest")
    visible = visible_categories_for(role)

    allowed = []
    # Only id + access_roles are pulled from the DB - this runs on every
    # query, so we keep the projection minimal.
    for chunk_id, access_roles in DocumentChunk.objects.values_list("id", "access_roles"):
        if visible & set(access_roles or []):
            allowed.append(chunk_id)
    return allowed


def allowed_document_ids(user) -> List[int]:
    from documents.models import Document

    role = getattr(user, "role", "guest")
    visible = visible_categories_for(role)

    allowed = []
    for doc_id, access_roles in Document.objects.values_list("id", "access_roles"):
        if visible & set(access_roles or []):
            allowed.append(doc_id)
    return allowed
