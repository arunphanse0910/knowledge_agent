from django.contrib import messages
from django.contrib.auth import login
from django.contrib.auth import views as auth_views
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.shortcuts import redirect, render
from django.core.exceptions import ValidationError
from django.contrib.auth import get_user_model

from .models import User


class RoleAwareLoginView(auth_views.LoginView):
    template_name = "accounts/login.html"
    redirect_authenticated_user = True


class SignUpForm(UserCreationForm):
    """
    Public registration form.

    Admin is intentionally excluded from public registration.
    Admin accounts should be created by an existing administrator.
    """

    class Meta:
        model = User
        fields = (
            "username",
            "email",
            "role",
            "department",
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.fields["role"].choices = [
            (User.Role.STUDENT, "Student"),
            (User.Role.FACULTY, "Faculty"),
            (User.Role.HR, "HR"),
            (User.Role.GUEST, "Guest"),
        ]

        self.fields["username"].widget.attrs.update({
            "autocomplete": "username",
        })

        self.fields["email"].widget.attrs.update({
            "autocomplete": "email",
        })

        self.fields["department"].widget.attrs.update({
            "placeholder": "Department (optional)",
        })

        self.fields["password1"].widget.attrs.update({
            "autocomplete": "new-password",
        })

        self.fields["password2"].widget.attrs.update({
            "autocomplete": "new-password",
        })

    def clean_email(self):
        email = self.cleaned_data.get("email", "").strip().lower()

        User = get_user_model()

        if User.objects.filter(email__iexact=email).exists():
            raise ValidationError(
                "An account with this email address already exists."
            )

        return email

    def save(self, commit=True):
        user = super().save(commit=False)

        # Never allow normal registration to create an admin account.
        if user.role == User.Role.ADMIN:
            user.role = User.Role.GUEST

        if commit:
            user.save()

        return user


def signup(request):
    if request.user.is_authenticated:
        return redirect("accounts:dashboard")

    if request.method == "POST":
        form = SignUpForm(request.POST)

        if form.is_valid():
            user = form.save()

            # Automatically log in the newly created account.
            login(request, user)

            messages.success(
                request,
                f"Welcome, {user.username}! Your {user.get_role_display()} "
                "account has been created successfully.",
            )

            return redirect("accounts:dashboard")
    else:
        form = SignUpForm()

    return render(
        request,
        "accounts/signup.html",
        {"form": form},
    )


@login_required
def dashboard(request):
    from documents.models import Document
    from governance.models import AuditLog, PendingApproval

    context = {
        "user": request.user,
        "document_count": Document.objects.count(),
        "ready_document_count": Document.objects.filter(
            status=Document.Status.READY
        ).count(),
    }

    if request.user.role == "admin":
        context["pending_approvals"] = PendingApproval.objects.filter(
            status="pending"
        ).count()
        context["recent_audit_events"] = AuditLog.objects.order_by(
            "-timestamp"
        )[:5]

    return render(
        request,
        "accounts/dashboard.html",
        context,
    )