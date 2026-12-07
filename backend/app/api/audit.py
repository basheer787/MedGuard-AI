from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.auth import require_roles
from app.db.session import get_db
from app.models.user import AuditLog, User

router = APIRouter(prefix="/audit", tags=["Audit and Usage"])


@router.get("")
def list_audit_events(skip: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200),
                      action: str | None = Query(default=None, max_length=80),
                      db: Session = Depends(get_db), user: User = Depends(require_roles("administrator"))):
    query = db.query(AuditLog)
    if action:
        query = query.filter(AuditLog.action == action)
    return query.order_by(AuditLog.id.desc()).offset(skip).limit(limit).all()
