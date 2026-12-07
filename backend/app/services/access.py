from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.models.patient import PatientAssignment
from app.models.user import User


def can_access_patient(db: Session, user: User, patient_id: int) -> bool:
    if user.role in {"administrator", "records_staff"}:
        return True
    return db.query(PatientAssignment.id).filter(
        PatientAssignment.patient_id == patient_id, PatientAssignment.user_id == user.id
    ).first() is not None


def require_patient_access(db: Session, user: User, patient_id: int) -> None:
    if not can_access_patient(db, user, patient_id):
        # Do not disclose whether an unassigned record exists.
        raise HTTPException(status_code=404, detail="Patient not found")
