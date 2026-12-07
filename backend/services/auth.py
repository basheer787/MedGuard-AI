"""Password hashing and short-lived signed sessions for prototype accounts."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path


SESSION_TTL_SECONDS = 60 * 60 * 12
SCRYPT_N = 2**14


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=8, p=1, dklen=64)
    return f"scrypt${SCRYPT_N}${base64.urlsafe_b64encode(salt).decode()}${base64.urlsafe_b64encode(derived).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algorithm, cost, salt_text, digest_text = stored.split("$", 3)
        if algorithm != "scrypt":
            return False
        salt = base64.urlsafe_b64decode(salt_text.encode())
        expected = base64.urlsafe_b64decode(digest_text.encode())
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=int(cost), r=8, p=1, dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, MemoryError):
        return False


def _secret_key() -> bytes:
    configured = os.getenv("AUTH_SECRET_KEY", "").strip()
    if configured:
        if len(configured) < 32:
            raise RuntimeError("AUTH_SECRET_KEY must contain at least 32 characters.")
        return configured.encode("utf-8")
    if os.getenv("DATABASE_URL", "").strip():
        raise RuntimeError("Set a stable AUTH_SECRET_KEY for account sessions when using PostgreSQL.")
    secret_file = Path(os.getenv("AUTH_SECRET_FILE", "data/.auth_secret"))
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return secret_file.read_bytes()
    secret = secrets.token_bytes(48)
    with os.fdopen(descriptor, "wb") as output:
        output.write(secret)
    return secret


def ensure_auth_secret() -> None:
    """Fail before creating an account if hosted session signing is misconfigured."""
    _secret_key()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def issue_session(user: dict) -> str:
    payload = {"sub": int(user["id"]), "email": user["email"],
               "name": user["display_name"], "exp": int(time.time()) + SESSION_TTL_SECONDS}
    body = _b64(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signature = _b64(hmac.new(_secret_key(), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{signature}"


def read_session(token: str) -> dict | None:
    try:
        body, signature = token.split(".", 1)
        expected = _b64(hmac.new(_secret_key(), body.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        if int(payload.get("exp", 0)) <= int(time.time()) or not int(payload.get("sub", 0)):
            return None
        return {"id": int(payload["sub"]), "email": str(payload["email"]),
                "display_name": str(payload["name"])}
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError, OSError):
        return None
