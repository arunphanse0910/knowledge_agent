import hashlib

from django.conf import settings
from django.db import models

ACCESS_ROLE_CHOICES = [
    ("public", "Public"),
    ("student", "Student"),
    ("faculty", "Faculty"),
    ("hr", "HR"),
]

DOCUMENT_TYPE_CHOICES = [
    ("policy", "Policy"),
    ("notice", "Notice"),
    ("form", "Form"),
    ("administrative", "Administrative"),
    ("other", "Other"),
]


def upload_path(instance, filename):
    return f"documents/{instance.department or 'general'}/{filename}"


class Document(models.Model):
    """Module 2 - Document Upload. `access_roles` is a JSON list of the
    category tags from rag_core/permissions.py's ROLE_VISIBILITY (e.g.
    ["hr"] or ["student", "faculty"]) rather than a separate
    document_permissions join table (the blueprint's Module 22 schema
    sketches one). A JSON list on the row avoids a join on every single
    retrieval call and needs no backend-specific array operators - see
    rag_core/permissions.py's docstring for the full reasoning. It costs
    us the ability to change one role's access without touching the
    document row, which is an acceptable trade at this scale.
    """

    class Status(models.TextChoices):
        UPLOADED = "uploaded", "Uploaded"
        PROCESSING = "processing", "Processing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    title = models.CharField(max_length=255)
    file = models.FileField(upload_to=upload_path)
    department = models.CharField(max_length=100, blank=True)
    document_type = models.CharField(max_length=20, choices=DOCUMENT_TYPE_CHOICES, default="policy")
    access_roles = models.JSONField(default=list, help_text="Categories that may see this document, e.g. [\"student\", \"faculty\"]")
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, related_name="uploaded_documents")

    status = models.CharField(max_length=16, choices=Status.choices, default=Status.UPLOADED)
    processing_error = models.TextField(blank=True)
    chunk_count = models.PositiveIntegerField(default=0)

    version = models.PositiveIntegerField(default=1)
    source = models.CharField(max_length=100, default="institutional upload")
    checksum = models.CharField(max_length=64, blank=True)

    upload_date = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.title

    def compute_checksum(self):
        sha256 = hashlib.sha256()
        self.file.seek(0)
        for block in iter(lambda: self.file.read(8192), b""):
            sha256.update(block)
        self.file.seek(0)
        return sha256.hexdigest()

    @property
    def is_scanned_source(self) -> bool:
        return self.chunks.filter(used_ocr=True).exists()


class DocumentChunk(models.Model):
    """Module 4 - each chunk retains document/page/section/access_roles,
    exactly the fields the blueprint's example chunk JSON calls for
    (chunk_id/document_id/page/section/role/text)."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    page = models.PositiveIntegerField(null=True, blank=True)
    section = models.CharField(max_length=255, blank=True)
    text = models.TextField()
    used_ocr = models.BooleanField(default=False)
    access_roles = models.JSONField(default=list)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["document_id", "id"]

    def __str__(self):
        location = f"p.{self.page}" if self.page else self.section
        return f"{self.document.title} [{location}]"
