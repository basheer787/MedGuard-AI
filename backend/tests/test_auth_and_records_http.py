import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.auth import get_current_user
from app.db.session import Base, get_db
from app.main import app


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        session = test_sessions()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    engine.dispose()


def test_registered_staff_can_manage_synthetic_patient_and_admission(client):
    registration = client.post(
        "/api/auth/register",
        json={"email": "staff@example.test", "display_name": "Synthetic Staff", "password": "synthetic-pass-123"},
    )
    assert registration.status_code == 201
    assert registration.json()["role"] == "records_staff"

    login = client.post(
        "/api/auth/login",
        json={"email": "STAFF@example.test", "password": "synthetic-pass-123"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert client.get("/api/auth/me", headers=headers).json()["email"] == "staff@example.test"

    patient = client.post(
        "/api/patients",
        headers=headers,
        json={"patient_code": "SYN-HTTP-1", "display_name": "Morgan Example"},
    )
    assert patient.status_code == 201
    patient_id = patient.json()["id"]
    assert len(client.get("/api/patients?search=SYN-HTTP-1", headers=headers).json()) == 1

    admission = client.post(
        "/api/admissions",
        headers=headers,
        json={
            "patient_id": patient_id,
            "admission_reference": "ADM-HTTP-1",
            "department": "General Medicine",
            "admission_date": "2026-03-10",
        },
    )
    assert admission.status_code == 201
    assert admission.json()["status"] == "open"
    assert client.get(f"/api/admissions?patient_id={patient_id}", headers=headers).json()[0]["id"] == admission.json()["id"]

    assert client.post("/api/auth/logout", headers=headers).status_code == 200
    assert client.get("/api/patients", headers=headers).status_code == 401
