from django.contrib.auth import views as auth_views
from django.urls import path

from . import views

app_name = "accounts"

urlpatterns = [
    path("login/", views.RoleAwareLoginView.as_view(), name="login"),
    path("signup/", views.signup, name="signup"),
    path(
        "logout/",
        auth_views.LogoutView.as_view(next_page="accounts:login"),
        name="logout",
    ),
    path("", views.dashboard, name="dashboard"),
]