from fastapi import APIRouter
from sqlalchemy import text
from app.db.session import engine

router = APIRouter(tags=["Health"])

@router.get("/health")
def health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        database = "connected"
    except Exception as exc:
        database = f"unavailable: {type(exc).__name__}"
    return {"application": "MedGuard AI", "status": "running",
            "database": database, "environment": "development"}
