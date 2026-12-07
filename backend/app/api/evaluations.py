from uuid import uuid4

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.auth import get_current_user, require_roles
from app.db.session import get_db
from app.models.document import EvaluationRun
from app.models.user import User
from app.services.audit import record_audit
from app.services.evaluations import CASES, run_cases
from app.services.model_router import available_provider_catalog

router = APIRouter(prefix="/evaluations", tags=["Evaluation Center"])


@router.get("/cases")
def cases(user: User = Depends(get_current_user)):
    return [{"test_id": test_id, "description": description} for test_id, description in CASES]


@router.post("/run")
def run_evaluations(db: Session = Depends(get_db), user: User = Depends(require_roles("records_staff", "clinician", "administrator"))):
    provider_models = [(p["provider"], model) for p in available_provider_catalog()
                       if p["configured"] and p.get("healthy") and p["free_policy_eligible"] for model in p["models"]]
    results = run_cases(role=user.role, available_models=provider_models)
    run_group = str(uuid4())
    for result in results:
        db.add(EvaluationRun(test_id=result.test_id, description=result.description,
                             expected=result.expected, actual=result.actual, status=result.status,
                             provider=None, model=None, latency_ms=0,
                             cost_info="free-only; deterministic fixture; no provider call",
                             error_info=result.error_info, run_group=run_group, created_by=user.id))
    record_audit(db, user_id=user.id, action="evaluation.run", resource_type="evaluation",
                 resource_id=run_group, details={"case_count": len(results),
                                                "pass_count": sum(item.status == "PASS" for item in results),
                                                "blocked_count": sum(item.status == "BLOCKED" for item in results)})
    db.commit()
    return {"run_group": run_group, "cases": [item.__dict__ for item in results],
            "summary": {"total": len(results), "passed": sum(item.status == "PASS" for item in results),
                        "failed": sum(item.status == "FAIL" for item in results),
                        "blocked": sum(item.status == "BLOCKED" for item in results)},
            "note": "Twelve deterministic fixtures (including independent manual/automatic routing checks); BLOCKED results need live provider or role-specific verification."}


@router.get("")
def evaluation_history(skip: int = Query(default=0, ge=0), limit: int = Query(default=50, ge=1, le=200),
                      db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return db.query(EvaluationRun).order_by(EvaluationRun.id.desc()).offset(skip).limit(limit).all()
