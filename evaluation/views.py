from django.shortcuts import get_object_or_404, render

from accounts.decorators import admin_required

from .models import EvalRun


@admin_required
def dashboard(request):
    """Screen 7 - Evaluation Dashboard. Shows every EvalRun so far so
    baseline vs hybrid vs full system can be compared side by side,
    exactly as the Section 34 table in the blueprint asks for."""
    runs = EvalRun.objects.filter(completed_at__isnull=False)
    return render(request, "evaluation/dashboard.html", {"runs": runs})


@admin_required
def run_detail(request, pk):
    run = get_object_or_404(EvalRun, pk=pk)
    results = run.results.select_related("gold_question")
    return render(request, "evaluation/run_detail.html", {"run": run, "results": results})
