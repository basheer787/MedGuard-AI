from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.user import AuthSession, User

password_hasher = PasswordHash.recommended()
JWT_ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return password_hasher.verify(password, password_hash)
    except (ValueError, TypeError):
        return False


def create_access_token(user: User, db: Session) -> tuple[str, datetime]:
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=settings.access_token_minutes)
    token_id = str(uuid4())
    encoded = jwt.encode(
        {"sub": str(user.id), "role": user.role, "jti": token_id, "iat": now, "exp": expires_at},
        settings.jwt_secret_key,
        algorithm=JWT_ALGORITHM,
    )
    db.add(AuthSession(
        user_id=user.id,
        token_id=token_id,
        expires_at=expires_at.replace(tzinfo=None),
    ))
    db.commit()
    return encoded, expires_at


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, settings.jwt_secret_key, algorithms=[JWT_ALGORITHM])
