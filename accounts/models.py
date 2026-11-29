from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    """Module 1 - User Authentication. `role` is the axis every
    permission check in rag_core/permissions.py runs against - see that
    module's docstring for the full student/faculty/hr/admin/guest
    visibility table."""

    class Role(models.TextChoices):
        STUDENT = "student", "Student"
        FACULTY = "faculty", "Faculty"
        HR = "hr", "HR"
        ADMIN = "admin", "Admin"
        GUEST = "guest", "Guest"

    role = models.CharField(max_length=16, choices=Role.choices, default=Role.GUEST)
    department = models.CharField(max_length=100, blank=True)

    def __str__(self):
        return f"{self.username} ({self.role})"

    @property
    def is_admin_role(self) -> bool:
        return self.role == self.Role.ADMIN
