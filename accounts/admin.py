from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as DjangoUserAdmin

from .models import User


@admin.register(User)
class UserAdmin(DjangoUserAdmin):
    fieldsets = DjangoUserAdmin.fieldsets + (
        ("Knowledge Agent role", {"fields": ("role", "department")}),
    )
    list_display = ("username", "email", "role", "department", "is_staff")
    list_filter = ("role", "is_staff", "is_superuser")
