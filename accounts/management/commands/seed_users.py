from django.core.management.base import BaseCommand

from accounts.models import User

DEMO_USERS = [
    # username, password, role, is_staff/is_superuser
    ("admin_demo", "AdminPass123!", User.Role.ADMIN, True, True),
    ("hr_demo", "HrPass123!", User.Role.HR, False, False),
    ("faculty_demo", "FacultyPass123!", User.Role.FACULTY, False, False),
    ("student_demo", "StudentPass123!", User.Role.STUDENT, False, False),
    ("guest_demo", "GuestPass123!", User.Role.GUEST, False, False),
]


class Command(BaseCommand):
    help = (
        "Creates one demo login per role (admin/hr/faculty/student/guest) with a "
        "known password, so Screen 4/Access Control of the demo (blueprint Section 36) "
        "can be run by just switching login accounts. Safe to re-run: existing users "
        "are updated in place, not duplicated."
    )

    def handle(self, *args, **options):
        for username, password, role, is_staff, is_superuser in DEMO_USERS:
            user, created = User.objects.get_or_create(username=username, defaults={
                "role": role, "is_staff": is_staff, "is_superuser": is_superuser,
            })
            user.role = role
            user.is_staff = is_staff
            user.is_superuser = is_superuser
            user.set_password(password)
            user.save()
            verb = "Created" if created else "Updated"
            self.stdout.write(self.style.SUCCESS(f"{verb} {username} (role={role}, password={password})"))

        self.stdout.write(self.style.WARNING(
            "\nThese are DEMO credentials with passwords committed in plain sight in "
            "this management command - fine for a local academic demo, never for a "
            "real deployment. Change or remove seed_users.py before deploying anywhere real."
        ))
