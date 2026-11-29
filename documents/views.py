from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from accounts.decorators import admin_required
from governance.audit import log_action

from .forms import DocumentUploadForm
from .models import Document


@admin_required
def upload_document(request):
    """Module 2 - Document Upload. Processing happens synchronously in
    the request/response cycle (see rag_core/pipeline.py's docstring for
    why that's a reasonable trade-off here) so the admin sees the result
    - ready or failed, with an error message - on the same page load."""
    if request.method == "POST":
        form = DocumentUploadForm(request.POST, request.FILES)
        if form.is_valid():
            document = form.save(commit=False)
            document.owner = request.user
            document.access_roles = form.cleaned_data["access_roles"]
            document.save()
            document.checksum = document.compute_checksum()
            document.save(update_fields=["checksum"])

            log_action(request.user, "document_upload", resource=document.title, result="uploaded")

            _process_and_report(request, document)
            return redirect("documents:list")
    else:
        form = DocumentUploadForm()

    return render(request, "documents/upload.html", {"form": form})


@admin_required
def document_list(request):
    documents = Document.objects.all().order_by("-upload_date")
    return render(request, "documents/list.html", {"documents": documents})


@admin_required
@require_POST
def reprocess_document(request, pk):
    document = get_object_or_404(Document, pk=pk)
    _process_and_report(request, document)
    return redirect("documents:list")


def _process_and_report(request, document):
    from rag_core.pipeline import ProcessingError, process_document

    try:
        count = process_document(document)
        messages.success(request, f"'{document.title}' processed: {count} chunks indexed.")
        log_action(request.user, "document_process", resource=document.title, result=f"ready ({count} chunks)")
    except ProcessingError as exc:
        messages.error(request, f"Failed to process '{document.title}': {exc}")
        log_action(request.user, "document_process", resource=document.title, result=f"failed: {exc}")
