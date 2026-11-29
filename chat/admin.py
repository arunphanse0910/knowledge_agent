from django.contrib import admin

from .models import Query, Response


class ResponseInline(admin.StackedInline):
    model = Response
    extra = 0
    readonly_fields = ("answer_text", "confidence_score", "confidence_category", "citations", "abstained")


@admin.register(Query)
class QueryAdmin(admin.ModelAdmin):
    list_display = ("question", "user", "timestamp")
    list_filter = ("user",)
    search_fields = ("question",)
    inlines = [ResponseInline]


@admin.register(Response)
class ResponseAdmin(admin.ModelAdmin):
    list_display = ("query", "confidence_category", "confidence_score", "abstained", "guardrail_flagged", "created_at")
    list_filter = ("confidence_category", "abstained", "guardrail_flagged")
