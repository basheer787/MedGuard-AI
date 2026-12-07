from io import BytesIO

import pymupdf
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.session import Base, get_db
from app.core.config import settings
from app.main import app
from app.models.user import User


def _pdf(text: str) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((72, 72), text)
        return document.tobytes()


def test_summary_citations_review_roles_and_evaluation_history(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_db():
        db = sessions()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_db
    try:
        with TestClient(app) as client:
            staff = client.post("/api/auth/register", json={
                "email": "summary-staff@example.test", "display_name": "Synthetic Staff",
                "password": "synthetic-pass-123",
            })
            assert staff.status_code == 201
            login = client.post("/api/auth/login", json={
                "email": "summary-staff@example.test", "password": "synthetic-pass-123",
            })
            staff_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
            patient = client.post("/api/patients", headers=staff_headers, json={
                "patient_code": "SUMMARY-SYN-1", "display_name": "Jordan Example",
            })
            assert patient.status_code == 201
            patient_id = patient.json()["id"]
            uploaded = client.post("/api/documents", headers=staff_headers,
                                   data={"patient_id": str(patient_id)},
                                   files={"file": ("synthetic.pdf", _pdf(
                                       "Synthetic note states follow-up appointment in two weeks. "
                                       "Medication DemoMed appears in the source text."), "application/pdf")})
            assert uploaded.status_code == 201
            summary_response = client.post("/api/summaries/generate", headers=staff_headers, json={
                "patient_id": patient_id, "mode": "evidence_only",
            })
            assert summary_response.status_code == 201, summary_response.text
            summary = summary_response.json()
            assert summary["status"] == "draft"
            assert summary["generation_mode"] == "evidence_only"
            assert any(claim["status"] == "supported" for claim in summary["verification"])

            content = summary["content"]
            target = next(section for section in content.values()
                          if isinstance(section, list) and section and isinstance(section[0], dict))
            target[0]["text"] = "Unsupported fabricated claim: diagnosis example."
            edited = client.patch(f"/api/summaries/{summary['id']}", headers=staff_headers,
                                  json={"content": content})
            assert edited.status_code == 200, edited.text
            assert any(claim["status"] == "not_found" for claim in edited.json()["verification"])

            review_user = client.post("/api/auth/register", json={
                "email": "summary-clinician@example.test", "display_name": "Synthetic Reviewer",
                "password": "synthetic-pass-123",
            })
            assert review_user.status_code == 201
            with sessions() as db:
                db.query(User).filter(User.email == "summary-clinician@example.test").update({"role": "clinician"})
                db.commit()
            clinician_login = client.post("/api/auth/login", json={
                "email": "summary-clinician@example.test", "password": "synthetic-pass-123",
            })
            clinician_headers = {"Authorization": f"Bearer {clinician_login.json()['access_token']}"}
            # No assignment means a clinician cannot discover this record.
            assert client.get(f"/api/patients/{patient_id}", headers=clinician_headers).status_code == 404

            with sessions() as db:
                db.query(User).filter(User.email == "summary-staff@example.test").update({"role": "administrator"})
                db.commit()
            admin_login = client.post("/api/auth/login", json={
                "email": "summary-staff@example.test", "password": "synthetic-pass-123",
            })
            admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
            assigned = client.post(f"/api/patients/{patient_id}/assignments", headers=admin_headers,
                                   json={"user_id": review_user.json()["id"]})
            assert assigned.status_code == 201
            assert client.get(f"/api/patients/{patient_id}", headers=clinician_headers).status_code == 200
            denied = client.post(f"/api/summaries/{summary['id']}/review", headers=clinician_headers,
                                 json={"action": "approve", "note": "Review attempted."})
            assert denied.status_code == 409

            run = client.post("/api/evaluations/run", headers=clinician_headers)
            assert run.status_code == 200
            assert run.json()["summary"]["total"] == 12
            assert {item["status"] for item in run.json()["cases"]} >= {"PASS", "BLOCKED"}
            assert client.get("/api/audit", headers=clinician_headers).status_code == 403
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
