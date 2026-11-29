"""
UI-layer role gating (e.g. hiding the upload screen from non-admins).

Important: this is a *convenience/UX* layer, not the security boundary.
The real, non-bypassable enforcement is rag_core/permissions.py's
allowed_chunk_ids(), which runs inside retrieval itself - the blueprint's
explicit "don't just hide it in the UI" warning for Module 1. Even if a
view here were mis-decorated, a user still could not retrieve chunks
outside their role's visibility, because the retrieval layer never
fetches them in the first place.
"""
from functools import wraps

from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied


def role_required(*roles):
    def decorator(view_func):
        @wraps(view_func)
        @login_required
        def wrapped(request, *args, **kwargs):
            if request.user.role not in roles:
                raise PermissionDenied("Your role does not have access to this page.")
            return view_func(request, *args, **kwargs)
        return wrapped
    return decorator


admin_required = role_required("admin")
