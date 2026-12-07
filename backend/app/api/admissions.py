from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.auth import get_current_user, require_roles
from app.db.session import get_db
from app.models.patient import Admission, Patient, PatientAssignment
from app.models.user import User
from app.schemas.admission import AdmissionCreate, AdmissionRead, AdmissionUpdate
from app.services.audit import record_audit
from app.services.access import require_patient_access

router = APIRouter(prefix="/admissions", tags=["Admissions"])
RECORD_EDITORS = ("records_staff", "clinician", "administrator")


@router.get("", response_model=list[AdmissionRead])
def list_admissions(
    patient_id: int | None = Query(default=None, gt=0),
    status_filter: str | None = Query(default=None, alias="status", pattern="^(open|discharged|cancelled)$"),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    query = db.query(Admission).join(Patient).filter(Patient.is_archived.is_(False))
    if user.role in {"clinician", "radiologist"}:
        query = query.join(PatientAssignment, PatientAssignment.patient_id == Admission.patient_id).filter(
            PatientAssignment.user_id == user.id)
    if patient_id is not None:
        query = query.filter(Admission.patient_id == patient_id)
    if status_filter:
        query = query.filter(Admission.status == status_filter)
    return query.order_by(Admission.id.desc()).offset(skip).limit(limit).all()


@router.post("", response_model=AdmissionRead, status_code=201)
def create_admission(
    payload: AdmissionCreate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*RECORD_EDITORS)),
):
    patient = db.query(Patient).filter(Patient.id == payload.patient_id, Patient.is_archived.is_(False)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Active patient not found")
    require_patient_access(db, user, patient.id)
    if db.query(Admission).filter(Admission.admission_reference == payload.admission_reference.strip()).first():
        raise HTTPException(status_code=409, detail="Admission reference already exists")
    admission = Admission(**payload.model_dump(exclude={"admission_reference"}),
                          admission_reference=payload.admission_reference.strip())
    db.add(admission)
    try:
        db.flush()
        record_audit(db, user_id=user.id, action="admission.created", resource_type="admission", resource_id=admission.id)
        db.commit()
        db.refresh(admission)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Admission reference already exists")
    return admission


@router.get("/{admission_id}", response_model=AdmissionRead)
def get_admission(admission_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    admission = db.query(Admission).join(Patient).filter(
        Admission.id == admission_id, Patient.is_archived.is_(False)
    ).first()
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    require_patient_access(db, user, admission.patient_id)
    return admission


@router.patch("/{admission_id}", response_model=AdmissionRead)
def update_admission(
    admission_id: int,
    payload: AdmissionUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*RECORD_EDITORS)),
):
    admission = db.query(Admission).filter(Admission.id == admission_id).first()
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    require_patient_access(db, user, admission.patient_id)
    values = payload.model_dump(exclude_unset=True)
    new_reference = values.get("admission_reference")
    if new_reference:
        new_reference = new_reference.strip()
        if db.query(Admission).filter(
            Admission.admission_reference == new_reference, Admission.id != admission_id
        ).first():
            raise HTTPException(status_code=409, detail="Admission reference already exists")
        values["admission_reference"] = new_reference
    admission_date = values.get("admission_date", admission.admission_date)
    discharge_date = values.get("discharge_date", admission.discharge_date)
    new_status = values.get("status", admission.status)
    if admission_date and discharge_date and discharge_date < admission_date:
        raise HTTPException(status_code=422, detail="discharge_date cannot be earlier than admission_date")
    if new_status == "discharged" and discharge_date is None:
        raise HTTPException(status_code=422, detail="A discharged admission requires discharge_date")
    for key, value in values.items():
        setattr(admission, key, value)
    record_audit(db, user_id=user.id, action="admission.updated", resource_type="admission",
                 resource_id=admission.id, details={"changed_fields": sorted(values.keys())})
    try:
        db.commit()
        db.refresh(admission)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Admission reference already exists")
    return admission


@router.delete("/{admission_id}", response_model=AdmissionRead)
def cancel_admission(
    admission_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*RECORD_EDITORS)),
):
    admission = db.query(Admission).filter(Admission.id == admission_id).first()
    if not admission:
        raise HTTPException(status_code=404, detail="Admission not found")
    require_patient_access(db, user, admission.patient_id)
    if admission.status == "cancelled":
        return admission
    admission.status = "cancelled"
    record_audit(db, user_id=user.id, action="admission.cancelled", resource_type="admission", resource_id=admission.id)
    db.commit()
    db.refresh(admission)
    return admission
