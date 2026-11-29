"""Load synthetic patients, admissions, and PDFs through the running local API.

Run from the repository root with backend/.venv/Scripts/python.exe.
Idempotent: existing patients, admission references, and document filenames are skipped.
"""
from __future__ import annotations

import getpass
from pathlib import Path

import httpx


API = "http://127.0.0.1:8000/api"
ROOT = Path(__file__).resolve().parent
DOCUMENTS = ROOT / "documents"

PATIENTS = [
    {"patient_code": "DEMO-E2E-001", "display_name": "Casey Fictional (Synthetic)",
     "date_of_birth": "1988-02-14", "notes": "Synthetic software-test record only. Never use for care."},
    {"patient_code": "DEMO-E2E-002", "display_name": "Taylor Example (Synthetic)",
     "date_of_birth": "1978-08-03", "notes": "Synthetic software-test record only. Never use for care."},
    {"patient_code": "DEMO-E2E-003", "display_name": "Jules Sample (Synthetic)",
     "date_of_birth": None, "notes": "Sparse synthetic software-test record. Never use for care."},
]

ADMISSIONS = [
    {"patient_code": "DEMO-E2E-001", "admission_reference": "E2E-ADM-001",
     "department": "General Medicine (simulated)", "admission_date": "2026-10-12",
     "discharge_date": "2026-10-14", "status": "discharged"},
    {"patient_code": "DEMO-E2E-002", "admission_reference": "E2E-ADM-002",
     "department": "Observation (simulated)", "admission_date": "2026-11-27",
     "discharge_date": None, "status": "open"},
]

DOCUMENT_LINKS = [
    ("DEMO-E2E-001", "E2E-ADM-001", "demo_e2e_001_discharge.pdf"),
    ("DEMO-E2E-001", "E2E-ADM-001", "demo_e2e_001_medication_test_worksheet.pdf"),
    ("DEMO-E2E-002", "E2E-ADM-002", "demo_e2e_002_progress_note.pdf"),
    ("DEMO-E2E-003", None, "demo_e2e_003_sparse_note.pdf"),
]


def ensure_ok(response: httpx.Response, action: str) -> dict | list:
    if not response.is_success:
        detail = response.text[:500]
        raise RuntimeError(f"{action} failed ({response.status_code}): {detail}")
    return response.json()


def main() -> None:
    print("This loader adds fictional test data to your local MedGuard database.")
    email = input("MedGuard login email: ").strip()
    password = getpass.getpass("MedGuard password: ")
    with httpx.Client(timeout=60) as client:
        auth = ensure_ok(client.post(f"{API}/auth/login", json={"email": email, "password": password}), "Login")
        client.headers["Authorization"] = f"Bearer {auth['access_token']}"
        existing_patients = ensure_ok(client.get(f"{API}/patients", params={"limit": 100}), "List patients")
        by_code = {item["patient_code"]: item for item in existing_patients}
        for payload in PATIENTS:
            if payload["patient_code"] in by_code:
                continue
            created = ensure_ok(client.post(f"{API}/patients", json=payload), f"Create {payload['patient_code']}")
            by_code[payload["patient_code"]] = created
            print(f"Created patient {payload['patient_code']}")

        existing_admissions = ensure_ok(client.get(f"{API}/admissions", params={"limit": 100}), "List admissions")
        by_reference = {item["admission_reference"]: item for item in existing_admissions}
        for item in ADMISSIONS:
            reference = item["admission_reference"]
            if reference in by_reference:
                continue
            patient_id = by_code[item["patient_code"]]["id"]
            payload = {key: value for key, value in item.items() if key != "patient_code"}
            payload["patient_id"] = patient_id
            created = ensure_ok(client.post(f"{API}/admissions", json=payload), f"Create {reference}")
            by_reference[reference] = created
            print(f"Created admission {reference}")

        for patient_code, reference, filename in DOCUMENT_LINKS:
            patient_id = by_code[patient_code]["id"]
            uploaded_docs = ensure_ok(client.get(f"{API}/documents", params={"patient_id": patient_id}),
                                      f"List documents for {patient_code}")
            if any(item["original_filename"] == filename for item in uploaded_docs):
                print(f"Skipped existing document {filename}")
                continue
            path = DOCUMENTS / filename
            admission_id = by_reference[reference]["id"] if reference else None
            data = {"patient_id": str(patient_id)}
            if admission_id is not None:
                data["admission_id"] = str(admission_id)
            with path.open("rb") as file_handle:
                result = ensure_ok(client.post(f"{API}/documents", data=data,
                                               files={"file": (filename, file_handle, "application/pdf")}),
                                   f"Upload {filename}")
            print(f"Uploaded {filename}: {result['status']}")

    print("Dataset loaded. Use the optional OCR PNG manually from Documents; it is not an X-ray image.")
    print("No clinical model or X-ray checkpoint was created by this loader.")


if __name__ == "__main__":
    main()
