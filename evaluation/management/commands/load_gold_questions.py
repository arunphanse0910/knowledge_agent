import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from evaluation.models import GoldQuestion

DEFAULT_PATH = Path(settings.BASE_DIR) / "dataset" / "questions" / "gold_questions.json"


class Command(BaseCommand):
    help = "Loads dataset/questions/gold_questions.json into the GoldQuestion table."

    def add_arguments(self, parser):
        parser.add_argument("--path", default=str(DEFAULT_PATH))
        parser.add_argument("--clear", action="store_true", help="Delete existing GoldQuestion rows first")

    def handle(self, *args, **options):
        path = Path(options["path"])
        if not path.exists():
            self.stdout.write(self.style.ERROR(f"No file at {path}"))
            return

        if options["clear"]:
            deleted, _ = GoldQuestion.objects.all().delete()
            self.stdout.write(f"Cleared {deleted} existing gold question row(s).")

        data = json.loads(path.read_text())
        created = 0
        for row in data:
            GoldQuestion.objects.create(
                question=row["question"],
                expected_answer=row.get("answer", ""),
                expected_document=row.get("document", ""),
                expected_page=row.get("page"),
                allowed_roles=row.get("allowed_roles", []),
                question_type=row.get("question_type", "simple"),
                asked_as_role=row.get("asked_as_role", "admin"),
            )
            created += 1

        self.stdout.write(self.style.SUCCESS(f"Loaded {created} gold questions from {path}"))
