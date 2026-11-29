from django.urls import path

from . import views

app_name = "documents"

urlpatterns = [
    path("upload/", views.upload_document, name="upload"),
    path("", views.document_list, name="list"),
    path("<int:pk>/reprocess/", views.reprocess_document, name="reprocess"),
]
