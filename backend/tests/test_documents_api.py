from io import BytesIO
import os

from PIL import Image
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import pymupdf

from app.core.config import settings
from app.db.session import Base, get_db
from app.main import app
from app.api import rag as rag_api
from app.services.retrieval import tokenize


@pytest.fixture(autouse=True)
def deterministic_embedding_stub(monkeypatch):
    def vectorize(text: str) -> list[float]:
        result = [0.0] * 128
        for token in tokenize(text):
            result[hash(token) % len(result)] += 1.0
        return result

    monkeypatch.setattr(rag_api, "embed_passages", lambda texts: [vectorize(text) for text in texts])
    monkeypatch.setattr(rag_api, "embed_query", vectorize)


@pytest.fixture
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        session = sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def _signed_in_patient(client):
    client.post("/api/auth/register", json={
        "email": "docstaff@example.test", "display_name": "Document Staff", "password": "synthetic-pass-123",
    })
    token_response = client.post("/api/auth/login", json={
        "email": "docstaff@example.test", "password": "synthetic-pass-123",
    })
    headers = {"Authorization": f"Bearer {token_response.json()['access_token']}"}
    patient_response = client.post("/api/patients", headers=headers, json={
        "patient_code": "DOC-SYN-1", "display_name": "Taylor Example",
    })
    return headers, patient_response.json()["id"]


def _text_pdf() -> bytes:
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Synthetic encounter summary for Taylor Example.")
        return pdf.tobytes()


def _pdf_with_text(text: str) -> bytes:
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), text)
        return pdf.tobytes()


def test_pdf_upload_is_patient_linked_and_returns_page_citations(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_id = _signed_in_patient(client)

    response = client.post(
        "/api/documents",
        headers=headers,
        data={"patient_id": str(patient_id)},
        files={"file": ("demo.pdf", _text_pdf(), "application/pdf")},
    )
    assert response.status_code == 201, response.text
    document = response.json()
    assert document["patient_id"] == patient_id
    assert document["media_type"] == "application/pdf"
    assert document["pages"][0]["page_number"] == 1
    assert document["status"] == "processed"
    assert "Synthetic encounter summary" in document["pages"][0]["extracted_text"]
    assert document["pages"][0]["extraction_method"] == "pdf_text"

    detail = client.get(f"/api/documents/{document['id']}", headers=headers)
    assert detail.status_code == 200
    assert len(detail.json()["pages"]) == 1
    assert client.get("/api/documents?patient_id=" + str(patient_id), headers=headers).json()[0]["id"] == document["id"]
    download = client.get(f"/api/documents/{document['id']}/download", headers=headers)
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/pdf"


def test_upload_rejects_spoofed_or_unsupported_file(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_id = _signed_in_patient(client)
    response = client.post(
        "/api/documents",
        headers=headers,
        data={"patient_id": str(patient_id)},
        files={"file": ("looks-like-a-pdf.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert response.status_code == 415


def test_png_upload_is_retained_with_explicit_ocr_status(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_id = _signed_in_patient(client)
    image = BytesIO()
    Image.new("RGB", (24, 24), "white").save(image, format="PNG")
    response = client.post(
        "/api/documents",
        headers=headers,
        data={"patient_id": str(patient_id)},
        files={"file": ("synthetic-scan.png", image.getvalue(), "image/png")},
    )
    assert response.status_code == 201, response.text
    document = response.json()
    assert document["media_type"] == "image/png"
    assert document["pages"][0]["page_number"] == 1
    assert document["status"] in {"processed", "needs_ocr"}


def test_image_upload_requires_patient_and_rejects_mismatched_admission(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_id = _signed_in_patient(client)
    image = BytesIO()
    Image.new("RGB", (20, 20), "white").save(image, format="PNG")
    response = client.post(
        "/api/documents",
        headers=headers,
        data={"patient_id": str(patient_id), "admission_id": "99999"},
        files={"file": ("scan.png", image.getvalue(), "image/png")},
    )
    assert response.status_code == 422
    assert "does not belong" in response.json()["detail"]


def test_evidence_query_returns_page_citation_and_never_crosses_patient_boundary(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_one = _signed_in_patient(client)
    upload_one = client.post(
        "/api/documents", headers=headers, data={"patient_id": str(patient_one)},
        files={"file": ("patient-one.pdf", _pdf_with_text("Synthetic encounter summary for Taylor Example."), "application/pdf")},
    )
    assert upload_one.status_code == 201, upload_one.text

    patient_two_response = client.post("/api/patients", headers=headers, json={
        "patient_code": "DOC-SYN-2", "display_name": "Jordan Example",
    })
    patient_two = patient_two_response.json()["id"]
    upload_two = client.post(
        "/api/documents", headers=headers, data={"patient_id": str(patient_two)},
        files={"file": ("patient-two.pdf", _pdf_with_text("Patient is taking fictional medication Zorvalin."), "application/pdf")},
    )
    assert upload_two.status_code == 201, upload_two.text

    found = client.post("/api/rag/query", headers=headers, json={
        "patient_id": patient_one, "question": "synthetic encounter summary", "top_k": 5,
    })
    assert found.status_code == 200, found.text
    result = found.json()
    assert result["no_answer"] is False
    assert result["answer"] is None
    assert result["citations"][0]["filename"] == "patient-one.pdf"
    assert result["citations"][0]["page_number"] == 1

    isolated = client.post("/api/rag/query", headers=headers, json={
        "patient_id": patient_one, "question": "fictional medication Zorvalin", "top_k": 5,
    })
    assert isolated.status_code == 200
    assert isolated.json()["no_answer"] is True
    assert isolated.json()["citations"] == []


@pytest.mark.skipif(os.getenv("MEDGUARD_RUN_MODEL_TESTS") != "1", reason="Run on demand after installing/caching the local model")
def test_http_evidence_query_uses_the_real_local_embedding_model(client, monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setattr(settings, "document_storage_dir", str(tmp_path / "documents"))
    headers, patient_id = _signed_in_patient(client)
    upload = client.post(
        "/api/documents", headers=headers, data={"patient_id": str(patient_id)},
        files={"file": ("medication-instructions.pdf", _pdf_with_text("Take one tablet every morning."), "application/pdf")},
    )
    assert upload.status_code == 201, upload.text

    result = client.post("/api/rag/query", headers=headers, json={
        "patient_id": patient_id, "question": "daily medication directions", "top_k": 5,
    })
    assert result.status_code == 200, result.text
    payload = result.json()
    assert payload["no_answer"] is False
    assert payload["embedding_model"] == settings.embedding_model
    assert payload["citations"][0]["filename"] == "medication-instructions.pdf"
