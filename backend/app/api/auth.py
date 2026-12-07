from datetime import datetime, timezone

import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import create_access_token, decode_access_token, hash_password, verify_password
from app.db.session import get_db
from app.models.user import AuthSession, User
from app.schemas.auth import AdminUserCreate, LoginRequest, RegisterRequest, TokenResponse, UserRead
from app.services.audit import record_audit

router = APIRouter(prefix="/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)
ROLE_NAMES = {"records_staff", "clinician", "radiologist", "administrator"}


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required or session expired",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if not credentials:
        raise unauthorized
    token = credentials.credentials
    try:
        claims = decode_access_token(token)
        user_id = int(claims["sub"])
        token_id = str(claims["jti"])
    except (jwt.InvalidTokenError, KeyError, TypeError, ValueError):
        raise unauthorized
    session = db.query(AuthSession).filter(AuthSession.token_id == token_id).first()
    if (not session or session.user_id != user_id or session.revoked_at is not None
            or session.expires_at <= datetime.now(timezone.utc).replace(tzinfo=None)):
        raise unauthorized
    user = db.query(User).filter(User.id == user_id, User.is_active.is_(True)).first()
    if not user or user.role not in ROLE_NAMES:
        raise unauthorized
    return user


def require_roles(*roles: str):
    def role_guard(user: User = Depends(get_current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="Your role is not permitted to perform this action")
        return user
    return role_guard


@router.post("/register", response_model=UserRead, status_code=201)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    """Public self-registration always creates a records_staff account."""
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = User(
        email=payload.email,
        display_name=payload.display_name.strip(),
        password_hash=hash_password(payload.password),
        role="records_staff",
    )
    db.add(user)
    try:
        db.flush()
        record_audit(db, user_id=user.id, action="account.registered", resource_type="user", resource_id=user.id)
        db.commit()
        db.refresh(user)
    except Exception:
        db.rollback()
        raise
    return user


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=401,
            detail="Email or password is incorrect",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token, expires_at = create_access_token(user, db)
    record_audit(db, user_id=user.id, action="auth.login", resource_type="session")
    db.commit()
    return TokenResponse(
        access_token=token,
        expires_in=max(1, int((expires_at - datetime.now(timezone.utc)).total_seconds())),
        user=user,
    )


@router.get("/me", response_model=UserRead)
def me(user: User = Depends(get_current_user)):
    return user


@router.post("/logout")
def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    claims = decode_access_token(credentials.credentials if credentials else "")
    session = db.query(AuthSession).filter(AuthSession.token_id == claims["jti"], AuthSession.user_id == user.id).first()
    if session and session.revoked_at is None:
        session.revoked_at = datetime.now(timezone.utc).replace(tzinfo=None)
        record_audit(db, user_id=user.id, action="auth.logout", resource_type="session", resource_id=session.id)
        db.commit()
    return {"message": "Session ended"}


@router.post("/users", response_model=UserRead, status_code=201)
def create_user(payload: AdminUserCreate, db: Session = Depends(get_db),
                admin: User = Depends(require_roles("administrator"))):
    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    user = User(
        email=payload.email,
        display_name=payload.display_name.strip(),
        password_hash=hash_password(payload.password),
        role=payload.role,
    )
    db.add(user)
    try:
        db.flush()
        record_audit(db, user_id=admin.id, action="account.created", resource_type="user", resource_id=user.id,
                     details={"role": user.role})
        db.commit()
        db.refresh(user)
    except Exception:
        db.rollback()
        raise
    return user
