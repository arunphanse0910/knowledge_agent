"""Thin helper so every app logs audit events the same way, instead of
constructing AuditLog rows ad hoc in five different views."""


def log_action(user, action, resource="", result="", details=None):
    from governance.models import AuditLog

    AuditLog.objects.create(
        user=user if getattr(user, "is_authenticated", False) else None,
        action=action,
        resource=resource,
        result=result,
        details=details or {},
    )
