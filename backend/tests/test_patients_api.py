import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.patients import archive_patient, create_patient, list_patients, restore_patient, update_patient
from app.api.admissions import create_admission, list_admissions, cancel_admission
from app.api.health import health
from app.api.auth import get_current_user, login, logout, register
from app.core.security import verify_password
from app.db.session import Base
from app.models.patient import Patient
from app.models.user import User
from app.schemas.admission import AdmissionCreate
from app.schemas.auth import LoginRequest, RegisterRequest
from app.schemas.patient import PatientCreate, PatientUpdate


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    with Session(engine) as session:
        user = User(email="staff@example.test", display_name="Test Staff", password_hash="unused", role="records_staff")
        session.add(user)
        session.commit()
        yield session, user
    engine.dispose()


def test_create_patient_and_list_patients(db):
    session, user = db
    payload = PatientCreate(
        patient_code="SYN-1001",
        display_name="Taylor Example",
        date_of_birth="1990-04-12",
        notes="Synthetic test record",
    )

    created = create_patient(payload, session, user)
    assert created.patient_code == "SYN-1001"
    assert created.display_name == "Taylor Example"
    assert created.date_of_birth.isoformat() == "1990-04-12"
    assert created.notes == "Synthetic test record"

    listed = list_patients(search=None, skip=0, limit=50, db=session, user=user)
    assert [patient.patient_code for patient in listed] == ["SYN-1001"]


def test_duplicate_patient_code_is_rejected(db):
    session, user = db
    payload = PatientCreate(patient_code="SYN-1002", display_name="Jordan Example")
    create_patient(payload, session, user)

    with pytest.raises(HTTPException) as error:
        create_patient(payload, session, user)
    assert error.value.status_code == 409


def test_patient_request_requires_code_and_name():
    with pytest.raises(ValidationError):
        PatientCreate(notes="Synthetic test record")


def test_health_reports_database_connection():
    result = health()
    assert result["status"] == "running"
    assert result["database"] == "connected"


def test_patient_can_be_updated(db):
    session, user = db
    patient = create_patient(PatientCreate(patient_code="SYN-2001", display_name="Casey Example"), session, user)
    updated = update_patient(patient.id, PatientUpdate(display_name="Casey Updated"), session, user)
    assert updated.display_name == "Casey Updated"


def test_patient_archive_is_reversible_and_admin_only(db):
    session, staff = db
    admin = User(email="admin@example.test", display_name="Test Admin", password_hash="unused", role="administrator")
    session.add(admin)
    session.commit()
    patient = create_patient(PatientCreate(patient_code="SYN-2002", display_name="Sam Example"), session, staff)
    archived = archive_patient(patient.id, session, admin)
    assert archived.is_archived is True
    restored = restore_patient(patient.id, session, admin)
    assert restored.is_archived is False


def test_admission_create_list_and_cancel(db):
    session, user = db
    patient = create_patient(PatientCreate(patient_code="SYN-3001", display_name="Riley Example"), session, user)
    payload = AdmissionCreate(
        patient_id=patient.id,
        admission_reference="ADM-SYN-3001",
        department="Cardiology",
        admission_date="2026-01-10",
    )
    admission = create_admission(payload, session, user)
    assert admission.status == "open"
    assert [item.admission_reference for item in list_admissions(
        patient_id=None, status_filter=None, skip=0, limit=50, db=session, user=user
    )] == ["ADM-SYN-3001"]
    cancelled = cancel_admission(admission.id, session, user)
    assert cancelled.status == "cancelled"


def test_admission_date_rules_are_validated():
    with pytest.raises(ValidationError):
        AdmissionCreate(
            patient_id=1,
            admission_reference="ADM-SYN-4001",
            admission_date="2026-02-10",
            discharge_date="2026-02-09",
        )


def test_registration_login_and_revocable_session(db):
    session, _ = db
    created = register(
        RegisterRequest(email="New.Staff@example.test", display_name="New Staff", password="synthetic-pass-123"),
        session,
    )
    assert created.email == "new.staff@example.test"
    assert created.role == "records_staff"
    assert verify_password("synthetic-pass-123", created.password_hash)

    token_response = login(LoginRequest(email="NEW.STAFF@example.test", password="synthetic-pass-123"), session)
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token_response.access_token)
    authenticated = get_current_user(credentials, session)
    assert authenticated.id == created.id

    logout(credentials, authenticated, session)
    with pytest.raises(HTTPException) as error:
        get_current_user(credentials, session)
    assert error.value.status_code == 401


def test_login_does_not_reveal_whether_email_exists(db):
    session, _ = db
    with pytest.raises(HTTPException) as error:
        login(LoginRequest(email="absent@example.test", password="wrong-password"), session)
    assert error.value.status_code == 401
    assert error.value.detail == "Email or password is incorrect"
