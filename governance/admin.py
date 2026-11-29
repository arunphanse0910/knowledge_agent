from django.contrib import admin

from .models import AuditLog, EscalationTicket, Feedback, PendingApproval


@admin.register(AuditLog)
class AuditLogAdmin(admin.ModelAdmin):
    list_display = ("timestamp", "user", "action", "resource", "result")
    list_filter = ("action",)
    search_fields = ("resource", "result", "user__username")
    readonly_fields = [f.name for f in AuditLog._meta.fields]

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ("response", "user", "is_positive", "reason", "escalated", "created_at")
    list_filter = ("is_positive", "reason", "escalated")


@admin.register(EscalationTicket)
class EscalationTicketAdmin(admin.ModelAdmin):
    list_display = ("id", "feedback", "status", "created_at", "resolved_at")
    list_filter = ("status",)


@admin.register(PendingApproval)
class PendingApprovalAdmin(admin.ModelAdmin):
    list_display = ("tool_name", "requested_by", "status", "reviewed_by", "created_at")
    list_filter = ("status", "tool_name")
