from django.contrib import admin

from .models import Document, DocumentChunk


class ChunkInline(admin.TabularInline):
    model = DocumentChunk
    extra = 0
    fields = ("page", "section", "used_ocr", "access_roles")
    readonly_fields = fields
    can_delete = False
    max_num = 10
    show_change_link = True


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "department", "document_type", "access_roles", "status", "chunk_count", "upload_date", "owner")
    list_filter = ("status", "document_type", "department")
    search_fields = ("title", "checksum")
    inlines = [ChunkInline]


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ("document", "page", "section", "used_ocr", "access_roles")
    list_filter = ("used_ocr", "document")
    search_fields = ("text",)
