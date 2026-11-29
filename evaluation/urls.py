from django.urls import path

from . import views

app_name = "evaluation"

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("<int:pk>/", views.run_detail, name="run_detail"),
]
