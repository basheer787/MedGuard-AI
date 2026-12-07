from app.models.user import AuditLog


def record_audit(db, *, user_id: int | None, action: str, resource_type: str,
                 resource_id: int | str | None = None, details: dict | None = None) -> None:
    """Record workflow metadata only; never pass passwords or clinical note text."""
    db.add(AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=str(resource_id) if resource_id is not None else None,
        details=details,
    ))
