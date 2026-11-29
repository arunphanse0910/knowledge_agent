from django.contrib import admin

from .models import EvalResult, EvalRun, GoldQuestion


@admin.register(GoldQuestion)
class GoldQuestionAdmin(admin.ModelAdmin):
    list_display = ("question", "question_type", "expected_document", "expected_page", "asked_as_role")
    list_filter = ("question_type", "asked_as_role")
    search_fields = ("question", "expected_document")


class EvalResultInline(admin.TabularInline):
    model = EvalResult
    extra = 0
    readonly_fields = [f.name for f in EvalResult._meta.fields]
    can_delete = False
    max_num = 0


@admin.register(EvalRun)
class EvalRunAdmin(admin.ModelAdmin):
    list_display = ("name", "use_hybrid", "use_reranker", "recall_at_5", "answer_accuracy",
                     "citation_precision", "hallucination_rate", "avg_latency_seconds", "started_at")
    inlines = [EvalResultInline]
