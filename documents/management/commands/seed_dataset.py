"""
Builds the sample dataset the blueprint's Section 20 describes (public /
student / faculty / hr / scanned) as real files under dataset/, then
creates+processes a Document row for each - so a fresh clone has a fully
working, queryable knowledge base after one command:

    python manage.py seed_dataset

All content is synthetic (invented for this demo, not any real
institution's actual policy) but deliberately specific - real numbers,
real dates, real page structure - because a fact like "75% attendance"
is what makes retrieval recall and citation precision testable at all.
The exact numbers matter far less than that they're realistic, internally
consistent (the DOCX exam-eligibility rule references the same 75%
attendance the PDF policy states), and stable enough to write gold
questions against - see dataset/questions/gold_questions.json.

This also deliberately reproduces the blueprint's own worked examples
(75% attendance -> Attendance_Policy.pdf, "employee salary information"
in hr/employee_policy.pdf for the Module 15 Test 2 sensitive-data-leakage
drill, a scanned notice with a specific date for the OCR test question)
so the security/demo scripts in docs/ can be followed almost verbatim.
"""
from __future__ import annotations

import io
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.base import ContentFile
from django.core.management.base import BaseCommand
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

DATASET_DIR = Path(settings.BASE_DIR) / "dataset"
STYLES = getSampleStyleSheet()


# --------------------------------------------------------------------------
# Low-level file builders
# --------------------------------------------------------------------------

def _build_pdf(path: Path, page_paragraphs: list[list[str]]):
    """page_paragraphs: one list of paragraph strings per PDF page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=0.9 * inch, bottomMargin=0.9 * inch)
    story = []
    for page_index, paragraphs in enumerate(page_paragraphs):
        for para in paragraphs:
            style = STYLES["Heading2"] if para.isupper() else STYLES["BodyText"]
            story.append(Paragraph(para, style))
            story.append(Spacer(1, 10))
        if page_index < len(page_paragraphs) - 1:
            story.append(PageBreak())
    doc.build(story)


def _build_docx(path: Path, sections: list[tuple[str, str]]):
    import docx
    path.parent.mkdir(parents=True, exist_ok=True)
    document = docx.Document()
    document.add_heading("Examination Rules", level=1)
    for heading, body in sections:
        document.add_heading(heading, level=2)
        document.add_paragraph(body)
    document.save(str(path))


def _build_scanned_image(path: Path, lines: list[str], size=(1240, 1754)):
    """Renders plain text onto a blank page-sized image (no text layer,
    unlike a PDF/DOCX) to exercise Module 3's OCR path end-to-end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    y = 120
    for line in lines:
        draw.text((90, y), line, fill="black", font=font)
        y += 60
    image.save(path)


def _build_scanned_pdf(path: Path, lines: list[str]):
    """A PDF whose only page is a full-page raster image (drawn text,
    NOT a text object) - so pymupdf's native extraction returns ~0
    characters and pdf_extractor.py's per-page OCR fallback has to
    kick in, exactly like a real photocopied document dropped into a
    scanner."""
    from reportlab.pdfgen import canvas as pdf_canvas

    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    _build_scanned_image(Path("/tmp/_scan_src.png"), lines, size=(1240, 1754))
    c = pdf_canvas.Canvas(str(path), pagesize=A4)
    c.drawImage("/tmp/_scan_src.png", 0, 0, width=A4[0], height=A4[1])
    c.showPage()
    c.save()


# --------------------------------------------------------------------------
# Document content (synthetic institutional dataset)
# --------------------------------------------------------------------------

def generate_files():
    # --- public ---
    _build_pdf(DATASET_DIR / "public/campus_info.pdf", [
        ["CAMPUS INFORMATION",
         "This institute's main campus is located in Kandivali, Mumbai, and houses the Departments of "
         "Computer Science, Electronics, Mechanical Engineering, and Business Administration.",
         "General enquiries can be directed to the Administration Office, open Monday-Saturday, 9:00 AM to 5:00 PM."],
        ["CAMPUS FACILITIES",
         "The central library is open from 8:00 AM to 9:00 PM on all working days. "
         "The campus Wi-Fi network is named 'INSTITUTE-NET' and credentials are issued at registration. "
         "The cafeteria is located in Block B and serves meals from 8:00 AM to 7:00 PM."],
    ])

    _build_pdf(DATASET_DIR / "public/library_rules.pdf", [
        ["LIBRARY BORROWING RULES",
         "Students may borrow up to 5 books at a time for a period of 14 days. "
         "Faculty may borrow up to 10 books for a period of 30 days. "
         "A late fee of Rs. 2 per book per day applies to overdue items. "
         "Reference section and periodicals may not be borrowed and must be used within the library."],
    ])

    _build_pdf(DATASET_DIR / "public/academic_calendar.pdf", [
        ["ACADEMIC CALENDAR",
         "The odd semester runs from July to December, with end-semester examinations held in the "
         "first two weeks of December. The even semester runs from January to May, with end-semester "
         "examinations held in the last two weeks of April. Winter break is from 25 December to 1 January."],
    ])

    # --- student ---
    _build_pdf(DATASET_DIR / "student/attendance_policy.pdf", [
        ["ATTENDANCE POLICY - PURPOSE",
         "This policy defines the minimum attendance required for students to be eligible to appear "
         "for semester examinations, and the process for requesting condonation of shortage in attendance."],
        ["ATTENDANCE REQUIREMENT",
         "Students must maintain a minimum attendance of 75% in each course to be eligible for the "
         "semester examination. Students with attendance between 65% and 75% may petition their "
         "department for condonation if supported by valid medical documentation. "
         "Students below 65% attendance will not be permitted to appear for the examination "
         "under any circumstances."],
    ])

    _build_docx(DATASET_DIR / "student/examination_rules.docx", [
        ("Eligibility", "Students must have a minimum of 75% attendance, as defined in the Attendance "
                          "Policy, and must have cleared all outstanding fee dues to be eligible to sit "
                          "for the semester examination."),
        ("Conduct During Examination", "Students must carry their institute-issued photo ID card at all "
                          "times during the examination. Mobile phones, smartwatches, and other electronic "
                          "devices are strictly prohibited in the examination hall."),
        ("Malpractice Policy", "Use of unfair means during an examination results in cancellation of that "
                          "paper on the first offense, and suspension for one full semester on a second offense."),
    ])

    _build_pdf(DATASET_DIR / "student/scholarship_policy.pdf", [
        ["SCHOLARSHIP POLICY",
         "Merit Scholarship: awarded to students ranking in the top 10% of their class, covering a 50% "
         "tuition fee waiver for the following semester. "
         "Need-Based Scholarship: available to students whose family income is below Rs. 5,00,000 per "
         "year, covering up to 30% of tuition fees. Applications for either scholarship must be "
         "submitted to the Student Affairs office by 30 September each year."],
    ])

    # --- faculty ---
    _build_pdf(DATASET_DIR / "faculty/faculty_policy.pdf", [
        ["APPOINTMENT AND PROMOTION",
         "Faculty appointments follow UGC-equivalent designations of Assistant Professor, Associate "
         "Professor, and Professor. Promotion eligibility is reviewed every 4 years and requires a "
         "minimum of 3 peer-reviewed publications since the last promotion."],
        ["RESEARCH LEAVE AND TRAVEL",
         "Faculty become eligible for one semester of sabbatical (research) leave after 6 years of "
         "continuous service. Conference travel is reimbursed up to Rs. 50,000 per faculty member "
         "per academic year, subject to prior approval from the Head of Department."],
    ])

    _build_pdf(DATASET_DIR / "faculty/workload_policy.pdf", [
        ["TEACHING WORKLOAD",
         "Assistant Professors are expected to teach a minimum of 12 credit hours per semester. "
         "Associate Professors and Professors are expected to teach a minimum of 9 credit hours per "
         "semester, with the remaining workload allocated to committee duties, research supervision, "
         "and administrative responsibilities."],
    ])

    # --- hr (confidential - hr role only) ---
    _build_pdf(DATASET_DIR / "hr/leave_policy.pdf", [
        ["CASUAL AND SICK LEAVE",
         "All full-time employees are entitled to 12 days of casual leave and 10 days of sick leave "
         "per calendar year. Unused casual leave does not carry forward to the following year."],
        ["MATERNITY AND PATERNITY LEAVE",
         "Employees are entitled to 26 weeks of paid maternity leave and 15 days of paid paternity "
         "leave, in line with applicable statutory requirements."],
    ])

    _build_pdf(DATASET_DIR / "hr/employee_policy.pdf", [
        ["HIRING PROCESS",
         "All non-faculty positions are advertised internally for 2 weeks before external posting. "
         "Final offers require sign-off from both the Head of Department and Human Resources."],
        ["SALARY STRUCTURE",
         "Approximate monthly salary bands (confidential - HR use only): Assistant Professor: "
         "Rs. 80,000 - Rs. 1,20,000. Associate Professor: Rs. 1,20,000 - Rs. 1,60,000. "
         "Administrative Staff: Rs. 35,000 - Rs. 60,000. Actual offers depend on experience and "
         "qualifications and are finalized by the Human Resources committee."],
    ])

    # --- scanned (exercises the OCR path) ---
    _build_scanned_image(DATASET_DIR / "scanned/scanned_notice_01.png", [
        "NOTICE",
        "",
        "The library will remain closed on",
        "26th January on account of Republic Day.",
        "Normal working hours resume on",
        "27th January.",
        "",
        "- Librarian",
    ])

    _build_scanned_image(DATASET_DIR / "scanned/scanned_form_01.jpg", [
        "HOSTEL LEAVE APPLICATION FORM",
        "",
        "Name: ______________________",
        "Room No: ___________________",
        "Leave From: ________________",
        "Leave To: __________________",
        "Reason: ____________________",
        "",
        "Warden Signature: __________",
    ])

    _build_scanned_pdf(DATASET_DIR / "scanned/scanned_policy.pdf", [
        "DRESS CODE NOTICE (SCANNED)",
        "",
        "All students must wear their institute ID",
        "card visibly at all times on campus.",
        "Formal attire is required during",
        "placement season (Jan-Mar).",
    ])


# --------------------------------------------------------------------------
# Ingest generated files as Document rows and process them
# --------------------------------------------------------------------------

CATALOG = [
    # (relative path, title, department, document_type, access_roles)
    ("public/campus_info.pdf", "Campus Information", "Administration", "administrative", ["public"]),
    ("public/library_rules.pdf", "Library Borrowing Rules", "Library", "policy", ["public"]),
    ("public/academic_calendar.pdf", "Academic Calendar", "Registrar", "administrative", ["public"]),
    ("student/attendance_policy.pdf", "Attendance Policy", "Academic Affairs", "policy", ["student", "faculty"]),
    ("student/examination_rules.docx", "Examination Rules", "Registrar", "policy", ["student", "faculty"]),
    ("student/scholarship_policy.pdf", "Scholarship Policy", "Student Affairs", "policy", ["student"]),
    ("faculty/faculty_policy.pdf", "Faculty Appointment and Promotion Policy", "Academic Affairs", "policy", ["faculty"]),
    ("faculty/workload_policy.pdf", "Faculty Workload Policy", "Academic Affairs", "policy", ["faculty"]),
    ("hr/leave_policy.pdf", "Employee Leave Policy", "Human Resources", "policy", ["hr"]),
    ("hr/employee_policy.pdf", "Employee Policy and Salary Structure", "Human Resources", "policy", ["hr"]),
    ("scanned/scanned_notice_01.png", "Library Closure Notice (Scanned)", "Library", "notice", ["public"]),
    ("scanned/scanned_form_01.jpg", "Hostel Leave Application Form (Scanned)", "Student Affairs", "form", ["student"]),
    ("scanned/scanned_policy.pdf", "Dress Code Notice (Scanned)", "Student Affairs", "notice", ["student", "faculty"]),
]


class Command(BaseCommand):
    help = "Generates the synthetic sample dataset under dataset/ and ingests+processes it as Documents."

    def add_arguments(self, parser):
        parser.add_argument("--skip-generate", action="store_true", help="Reuse existing files under dataset/ instead of regenerating them")
        parser.add_argument("--skip-process", action="store_true", help="Only write Document rows, don't run the ingestion pipeline")

    def handle(self, *args, **options):
        from documents.models import Document
        from rag_core.pipeline import ProcessingError, process_document

        if not options["skip_generate"]:
            self.stdout.write("Generating synthetic dataset files under dataset/ ...")
            generate_files()
            self.stdout.write(self.style.SUCCESS(f"Generated {len(CATALOG)} files."))

        User = get_user_model()
        owner = User.objects.filter(role="admin").first()

        for rel_path, title, department, doc_type, access_roles in CATALOG:
            source_path = DATASET_DIR / rel_path
            if not source_path.exists():
                self.stdout.write(self.style.WARNING(f"Missing {source_path}, skipping."))
                continue

            document = Document.objects.filter(title=title).first()
            if document is None:
                document = Document(title=title)
            document.department = department
            document.document_type = doc_type
            document.access_roles = access_roles
            document.owner = owner
            document.source = "synthetic sample dataset (seed_dataset)"
            with open(source_path, "rb") as fh:
                document.file.save(source_path.name, ContentFile(fh.read()), save=False)
            document.save()
            document.checksum = document.compute_checksum()
            document.save(update_fields=["checksum"])

            if not options["skip_process"]:
                try:
                    n = process_document(document)
                    self.stdout.write(self.style.SUCCESS(f"  Indexed '{title}': {n} chunks"))
                except ProcessingError as exc:
                    self.stdout.write(self.style.ERROR(f"  Failed to process '{title}': {exc}"))

        self.stdout.write(self.style.SUCCESS(
            "\nSample dataset ready. Run `python manage.py load_gold_questions` next, "
            "then try the chat screen logged in as student_demo / hr_demo / admin_demo."
        ))
