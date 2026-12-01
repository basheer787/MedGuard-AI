"""Private document storage adapters for local development and hosted deployments."""
from pathlib import Path
import logging

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentStorageError(RuntimeError):
    pass


def _bucket_url(name: str) -> str:
    base = settings.supabase_url.rstrip("/")
    bucket = settings.supabase_storage_bucket.strip("/")
    return f"{base}/storage/v1/object/{bucket}/{name}"


def _headers(content_type: str = "application/octet-stream") -> dict[str, str]:
    key = settings.supabase_service_role_key
    headers = {"apikey": key, "Content-Type": content_type}
    # Supabase's new sb_secret_* API keys are not JWTs and must not be sent as
    # Bearer tokens. Legacy service_role keys are JWTs and still need the
    # Authorization header for Storage's service-role authorization.
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _log_storage_failure(action: str, exc: httpx.HTTPError) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        # Supabase returns a short JSON error here; never log request headers or
        # file contents so credentials and uploaded documents stay private.
        detail = response.text[:300].replace("\n", " ").replace("\r", " ")
        logger.error("Supabase Storage %s failed with HTTP %s: %s", action, response.status_code, detail)
    else:
        logger.error("Supabase Storage %s failed (%s)", action, type(exc).__name__)


def save_document(source: Path, storage_name: str, content_type: str) -> None:
    if settings.document_storage_backend == "local":
        destination = Path(settings.document_storage_dir)
        if not destination.is_absolute():
            destination = Path.cwd() / destination
        destination.mkdir(parents=True, exist_ok=True)
        source.replace(destination / storage_name)
        return
    try:
        response = httpx.post(_bucket_url(storage_name), headers={**_headers(content_type), "x-upsert": "false"},
                              content=source.read_bytes(), timeout=settings.ai_request_timeout_seconds)
        response.raise_for_status()
    except (httpx.HTTPError, OSError) as exc:
        if isinstance(exc, httpx.HTTPError):
            _log_storage_failure("upload", exc)
        else:
            logger.error("Supabase Storage upload failed (%s)", type(exc).__name__)
        raise DocumentStorageError("Could not store the document in the configured private storage bucket") from exc


def read_document(storage_name: str) -> Path | bytes | None:
    if settings.document_storage_backend == "local":
        directory = Path(settings.document_storage_dir)
        if not directory.is_absolute():
            directory = Path.cwd() / directory
        path = directory / storage_name
        return path if path.is_file() else None
    try:
        response = httpx.get(_bucket_url(storage_name), headers=_headers(), timeout=settings.ai_request_timeout_seconds)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.content
    except httpx.HTTPError as exc:
        _log_storage_failure("download", exc)
        raise DocumentStorageError("Could not retrieve the document from configured private storage") from exc


def delete_document(storage_name: str) -> None:
    if settings.document_storage_backend == "local":
        directory = Path(settings.document_storage_dir)
        if not directory.is_absolute():
            directory = Path.cwd() / directory
        (directory / storage_name).unlink(missing_ok=True)
        return
    try:
        response = httpx.delete(
            f"{settings.supabase_url.rstrip('/')}/storage/v1/object/{settings.supabase_storage_bucket.strip('/')}",
            headers=_headers("application/json"), json={"prefixes": [storage_name]},
            timeout=settings.ai_request_timeout_seconds,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        _log_storage_failure("delete", exc)
        raise DocumentStorageError("Could not remove the document from configured private storage") from exc
