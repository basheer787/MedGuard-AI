from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.auth import get_current_user, require_roles
from app.db.session import get_db
from app.models.patient import Patient, PatientAssignment
from app.models.user import User
from app.schemas.patient import PatientCreate, PatientRead, PatientUpdate
from app.services.audit import record_audit
from app.services.access import require_patient_access

router = APIRouter(prefix="/patients", tags=["Patients"])
RECORD_EDITORS = ("records_staff", "clinician", "administrator")


class PatientAssignmentCreate(BaseModel):
    user_id: int = Field(gt=0)


@router.get("", response_model=list[PatientRead])
def list_patients(
    search: str | None = Query(default=None, max_length=120),
    include_archived: bool = False,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if include_archived and user.role != "administrator":
        raise HTTPException(status_code=403, detail="Only administrators can view archived records")
    query = db.query(Patient)
    if user.role in {"clinician", "radiologist"}:
        query = query.join(PatientAssignment, PatientAssignment.patient_id == Patient.id).filter(
            PatientAssignment.user_id == user.id)
    if not include_archived:
        query = query.filter(Patient.is_archived.is_(False))
    if search and search.strip():
        term = f"%{search.strip()}%"
        query = query.filter(or_(Patient.display_name.ilike(term), Patient.patient_code.ilike(term)))
    return query.order_by(Patient.id.desc()).offset(skip).limit(limit).all()


@router.post("", response_model=PatientRead, status_code=201)
def create_patient(
    payload: PatientCreate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*RECORD_EDITORS)),
):
    existing = db.query(Patient).filter(Patient.patient_code == payload.patient_code.strip()).first()
    if existing:
        raise HTTPException(status_code=409, detail="Patient code already exists")
    patient = Patient(**payload.model_dump(exclude={"patient_code", "display_name"}),
                      patient_code=payload.patient_code.strip(), display_name=payload.display_name.strip())
    db.add(patient)
    try:
        db.flush()
        record_audit(db, user_id=user.id, action="patient.created", resource_type="patient", resource_id=patient.id)
        db.commit()
        db.refresh(patient)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Patient code already exists")
    return patient


@router.get("/{patient_id}", response_model=PatientRead)
def get_patient(patient_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(False)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    require_patient_access(db, user, patient_id)
    return patient


@router.patch("/{patient_id}", response_model=PatientRead)
def update_patient(
    patient_id: int,
    payload: PatientUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*RECORD_EDITORS)),
):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(False)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    require_patient_access(db, user, patient_id)
    values = payload.model_dump(exclude_unset=True)
    if "patient_code" in values and values["patient_code"]:
        values["patient_code"] = values["patient_code"].strip()
        duplicate = db.query(Patient).filter(Patient.patient_code == values["patient_code"], Patient.id != patient_id).first()
        if duplicate:
            raise HTTPException(status_code=409, detail="Patient code already exists")
    if "display_name" in values and values["display_name"] is not None:
        values["display_name"] = values["display_name"].strip()
    for key, value in values.items():
        setattr(patient, key, value)
    record_audit(db, user_id=user.id, action="patient.updated", resource_type="patient", resource_id=patient.id,
                 details={"changed_fields": sorted(values.keys())})
    try:
        db.commit()
        db.refresh(patient)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Patient code already exists")
    return patient


@router.get("/{patient_id}/assignments")
def list_patient_assignments(patient_id: int, db: Session = Depends(get_db),
                             admin: User = Depends(require_roles("administrator"))):
    patient = db.query(Patient.id).filter(Patient.id == patient_id).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    return db.query(PatientAssignment).filter(PatientAssignment.patient_id == patient_id).order_by(PatientAssignment.id).all()


@router.post("/{patient_id}/assignments", status_code=201)
def assign_patient(patient_id: int, payload: PatientAssignmentCreate, db: Session = Depends(get_db),
                   admin: User = Depends(require_roles("administrator"))):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(False)).first()
    assigned_user = db.query(User).filter(User.id == payload.user_id, User.is_active.is_(True)).first()
    if not patient or not assigned_user:
        raise HTTPException(status_code=404, detail="Patient or active user not found")
    if assigned_user.role not in {"clinician", "radiologist"}:
        raise HTTPException(status_code=422, detail="Patient assignments are limited to clinicians and radiologists")
    existing = db.query(PatientAssignment).filter(PatientAssignment.patient_id == patient_id,
                                                  PatientAssignment.user_id == assigned_user.id).first()
    if existing:
        return existing
    assignment = PatientAssignment(patient_id=patient_id, user_id=assigned_user.id, assigned_by=admin.id)
    db.add(assignment)
    record_audit(db, user_id=admin.id, action="patient.assigned", resource_type="patient", resource_id=patient_id,
                 details={"assigned_user_id": assigned_user.id})
    db.commit()
    db.refresh(assignment)
    return assignment


@router.delete("/{patient_id}/assignments/{user_id}")
def unassign_patient(patient_id: int, user_id: int, db: Session = Depends(get_db),
                     admin: User = Depends(require_roles("administrator"))):
    assignment = db.query(PatientAssignment).filter(PatientAssignment.patient_id == patient_id,
                                                     PatientAssignment.user_id == user_id).first()
    if not assignment:
        raise HTTPException(status_code=404, detail="Assignment not found")
    db.delete(assignment)
    record_audit(db, user_id=admin.id, action="patient.unassigned", resource_type="patient", resource_id=patient_id,
                 details={"assigned_user_id": user_id})
    db.commit()
    return {"message": "Patient access assignment removed"}


@router.delete("/{patient_id}", response_model=PatientRead)
def archive_patient(
    patient_id: int,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles("administrator")),
):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(False)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")
    patient.is_archived = True
    record_audit(db, user_id=admin.id, action="patient.archived", resource_type="patient", resource_id=patient.id)
    db.commit()
    db.refresh(patient)
    return patient


@router.post("/{patient_id}/restore", response_model=PatientRead)
def restore_patient(
    patient_id: int,
    db: Session = Depends(get_db),
    admin: User = Depends(require_roles("administrator")),
):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(True)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Archived patient not found")
    patient.is_archived = False
    record_audit(db, user_id=admin.id, action="patient.restored", resource_type="patient", resource_id=patient.id)
    db.commit()
    db.refresh(patient)
    return patient
