from django import forms

from .models import ACCESS_ROLE_CHOICES, Document


class DocumentUploadForm(forms.ModelForm):
    access_roles = forms.MultipleChoiceField(
        choices=ACCESS_ROLE_CHOICES,
        widget=forms.CheckboxSelectMultiple,
        help_text="Who can this document be retrieved for? Admin can always see everything.",
    )

    class Meta:
        model = Document
        fields = ["title", "file", "department", "document_type", "access_roles"]

    def clean_file(self):
        file = self.cleaned_data["file"]
        allowed_ext = (".pdf", ".docx", ".png", ".jpg", ".jpeg")
        if not file.name.lower().endswith(allowed_ext):
            raise forms.ValidationError(f"Unsupported file type. Allowed: {', '.join(allowed_ext)}")
        max_mb = 25
        if file.size > max_mb * 1024 * 1024:
            raise forms.ValidationError(f"File too large (max {max_mb}MB for this demo prototype).")
        return file
