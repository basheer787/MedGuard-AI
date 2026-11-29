"""Generate the small, fictional MedGuard end-to-end test-data pack."""
from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "documents"
DOCS.mkdir(parents=True, exist_ok=True)

CASES = [
    {
        "filename": "demo_e2e_001_discharge.pdf",
        "title": "Synthetic discharge record - case 001",
        "text": """Patient: Casey Fictional (Synthetic)
Record ID: DEMO-E2E-001
Admission reference: E2E-ADM-001
Admission date: 12 October 2026
Discharge date: 14 October 2026
Department: General Medicine (simulated)

Presenting complaint: The fictional patient reported an intermittent dry cough for three days.
Associated symptoms: The sample record states no chest discomfort and no shortness of breath.
Observation: A fabricated software-test value records oxygen saturation of 98 percent on room air.
Diagnosis: No diagnosis is supplied in this test record.
Hospital course: No hospital-course details are supplied in this test record.
Medication reconciliation: See the separate medication test worksheet. All medication-like names and numbers there are invented placeholders, not real medication orders.
Discharge instructions: No discharge instructions are supplied in this test record.
Follow-up: No follow-up details are supplied in this test record.

This entire document is fabricated for software testing. It describes no real person, clinical encounter, diagnosis, or treatment. Do not use it for care.""",
    },
    {
        "filename": "demo_e2e_001_medication_test_worksheet.pdf",
        "title": "Synthetic medication reconciliation test worksheet - case 001",
        "text": """Patient: Casey Fictional (Synthetic)
Record ID: DEMO-E2E-001
Admission reference: E2E-ADM-001

SOFTWARE TEST ONLY - NOT A MEDICATION LIST.
The following conflicting rows are deliberately fabricated to exercise source comparison. DemoMed-Training is not a real drug. The doses below are not prescriptions, recommendations, or instructions and must not be acted upon.

Worksheet A: DemoMed-Training, 5 mg once daily.
Worksheet B: DemoMed-Training, 10 mg once daily.
Reconciliation result: The source documents conflict. No real medication regimen can be concluded from these invented rows.

This entire document is fabricated for software testing. It describes no real person or clinical encounter. Do not use it for care.""",
    },
    {
        "filename": "demo_e2e_002_progress_note.pdf",
        "title": "Synthetic progress note - case 002",
        "text": """Patient: Taylor Example (Synthetic)
Record ID: DEMO-E2E-002
Admission reference: E2E-ADM-002
Admission date: 27 November 2026
Department: Observation (simulated)
Status: Open (synthetic example)

Presenting complaint: This fictional sample describes fatigue reported for two days.
Observation: Fabricated test values list temperature 36.8 degrees Celsius and pulse 76 beats per minute.
Investigations: The software fixture lists hemoglobin 13.4 g/dL and potassium 4.1 mmol/L. These are invented test values, not real results.
Diagnosis: Not documented in the supplied fictional note.
Medication reconciliation: Not documented in the supplied fictional note.
Plan and treatment: Not documented in the supplied fictional note.
Follow-up: Not documented in the supplied fictional note.

This entire document is fabricated for software testing. It describes no real person, clinical encounter, diagnosis, or treatment. Do not use it for care.""",
    },
    {
        "filename": "demo_e2e_003_sparse_note.pdf",
        "title": "Synthetic sparse note - case 003",
        "text": """Patient: Jules Sample (Synthetic)
Record ID: DEMO-E2E-003

This deliberately sparse fictional note contains a fabricated software-test observation: oxygen saturation 97 percent on room air.
Presenting complaint: Not documented.
Relevant history: Not documented.
Diagnosis: Not documented.
Medication reconciliation: Not documented.
Discharge instructions: Not documented.
Follow-up: Not documented.

This entire document is fabricated for software testing. It describes no real person, clinical encounter, diagnosis, or treatment. Do not use it for care.""",
    },
    {
        "filename": "demo_jordan_1003_intake_note.pdf",
        "title": "Synthetic intake note - Jordan test record",
        "text": """Patient: Jordan Testpatient (Synthetic)
Record ID: DEMO-1003
Admission reference: DEMO-ADM-1003
Admission date: 29 November 2026
Department: General Medicine (simulated)

Presenting complaint: This fictional software-test scenario records an intermittent dry cough for three days.
Associated symptoms: The synthetic note says no chest pain and no shortness of breath.
Observation: The invented test value is oxygen saturation 98 percent on room air.
Diagnosis: No diagnosis is provided in this source note.
Medication reconciliation: No medication list is provided in this source note.
Treatment: No treatment is provided in this source note.
Follow-up: No follow-up information is provided in this source note.

This entire document is fabricated for software testing. It describes no real person, clinical encounter, diagnosis, or treatment. Do not use it for care.""",
    },
]


def make_pdf(path: Path, title: str, body: str) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page(width=595, height=842)
    page.insert_text((48, 42), "MEDGUARD AI - SYNTHETIC TEST DATA - NOT FOR CLINICAL USE", fontsize=9, color=(0.1, 0.35, 0.5))
    page.insert_textbox(pymupdf.Rect(48, 64, 547, 112), title, fontsize=17, fontname="helv", color=(0.08, 0.2, 0.34))
    page.insert_textbox(pymupdf.Rect(48, 130, 547, 778), body, fontsize=10, fontname="helv", lineheight=1.35, color=(0.12, 0.16, 0.2))
    page.insert_text((48, 814), "FICTIONAL SOFTWARE FIXTURE | No real patient data", fontsize=8, color=(0.65, 0.15, 0.12))
    pdf.save(path)
    pdf.close()


for case in CASES:
    make_pdf(DOCS / case["filename"], case["title"], case["text"])

# Optional scan-like image for document OCR only; it is not an X-ray image.
image = Image.new("RGB", (1600, 2000), "white")
draw = ImageDraw.Draw(image)
font_candidates = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/calibri.ttf"),
]
font_path = next((item for item in font_candidates if item.exists()), None)
font = ImageFont.truetype(str(font_path), 38) if font_path else ImageFont.load_default()
scan_lines = [
    "MEDGUARD AI - SYNTHETIC OCR TEST",
    "NOT FOR CLINICAL USE - FICTIONAL DATA",
    "Patient: Jules Sample (Synthetic)",
    "Record ID: DEMO-E2E-003",
    "Software fixture observation: oxygen saturation 97 percent.",
    "No diagnosis or medication is documented in this fictional note.",
    "This image is a text scan sample, not a medical image.",
]
y = 180
for line in scan_lines:
    draw.text((100, y), line, fill="#172b3a", font=font)
    y += 150
image.save(DOCS / "demo_e2e_003_ocr_scan.png")

print(f"Generated {len(CASES)} synthetic PDFs and 1 optional OCR PNG in {DOCS}")
