from __future__ import annotations

import hashlib
import re
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session, selectinload

from app.api.auth import get_current_user, require_roles
from app.core.config import settings
from app.db.session import get_db
from app.models.document import ClinicalDocument, DocumentPage
from app.models.patient import Admission, Patient, PatientAssignment
from app.models.user import User
from app.schemas.document import DocumentDetail, DocumentRead
from app.services.audit import record_audit
from app.services.document_processing import DocumentProcessingError, extract_document, sniff_media_type
from app.services.access import require_patient_access
from app.services.document_storage import DocumentStorageError, delete_document, read_document, save_document

router = APIRouter(prefix="/documents", tags=["Documents"])
EDIT_ROLES = ("records_staff", "clinician", "administrator")
ALLOWED_TYPES = {
    "application/pdf": (".pdf", "application/pdf"),
    "image/png": (".png", "image/png"),
    "image/jpeg": (".jpg", "image/jpeg"),
}


def _safe_filename(filename: str | None) -> str:
    name = (filename or "upload").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    return (name or "clinical-document")[:255]


def _storage_dir() -> Path:
    directory = Path(settings.document_storage_dir)
    if not directory.is_absolute():
        directory = Path.cwd() / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory.resolve()


@router.post("", response_model=DocumentDetail, status_code=status.HTTP_201_CREATED)
async def upload_document(
    patient_id: int = Form(gt=0),
    admission_id: int | None = Form(default=None, gt=0),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*EDIT_ROLES)),
):
    patient = db.query(Patient).filter(Patient.id == patient_id, Patient.is_archived.is_(False)).first()
    if not patient:
        raise HTTPException(status_code=404, detail="Active patient not found")
    require_patient_access(db, user, patient_id)
    if admission_id is not None and not db.query(Admission).filter(
        Admission.id == admission_id, Admission.patient_id == patient_id
    ).first():
        raise HTTPException(status_code=422, detail="The selected admission does not belong to this patient")

    directory = _storage_dir()
    temporary = directory / f"{uuid4().hex}.upload"
    digest = hashlib.sha256()
    remote_storage_saved = False
    size = 0
    try:
        with temporary.open("wb") as target:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > settings.document_max_bytes:
                    raise HTTPException(status_code=413, detail=f"File exceeds the {settings.document_max_bytes // (1024 * 1024)} MB upload limit")
                digest.update(chunk)
                target.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="The uploaded file is empty")
        try:
            media_type = sniff_media_type(temporary)
        except DocumentProcessingError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        extension, canonical_mime = ALLOWED_TYPES[media_type]
        storage_name = f"{uuid4().hex}{extension}"
        try:
            pages, processing_status = extract_document(temporary, canonical_mime, settings.document_max_pages)
        except DocumentProcessingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        checksum = digest.hexdigest()
        duplicate = db.query(ClinicalDocument).filter(
            ClinicalDocument.patient_id == patient_id,
            ClinicalDocument.sha256 == checksum,
            ClinicalDocument.is_archived.is_(False),
        ).first()
        if duplicate:
            raise HTTPException(status_code=409, detail="This document is already attached to the selected patient")

        try:
            save_document(temporary, storage_name, canonical_mime)
            remote_storage_saved = settings.document_storage_backend == "supabase"
        except DocumentStorageError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        warnings = sum(bool(page.warning) for page in pages)
        message = "Text extracted with page-level references." if processing_status == "processed" else "File stored safely; OCR is needed before source text is available."
        if warnings:
            message += f" {warnings} page(s) have extraction warnings."
        document = ClinicalDocument(
            patient_id=patient_id,
            admission_id=admission_id,
            original_filename=_safe_filename(file.filename),
            storage_name=storage_name,
            media_type=canonical_mime,
            file_size=size,
            sha256=checksum,
            status=processing_status,
            processing_message=message,
            uploaded_by=user.id,
            pages=[DocumentPage(page_number=page.page_number, extracted_text=page.text,
                                extraction_method=page.method, warning=page.warning) for page in pages],
        )
        db.add(document)
        db.flush()
        record_audit(db, user_id=user.id, action="document.uploaded", resource_type="document",
                     resource_id=document.id,
                     details={"patient_id": patient_id, "media_type": canonical_mime,
                              "file_size": size, "sha256": checksum, "status": processing_status})
        db.commit()
        db.refresh(document)
        return document
    except HTTPException:
        db.rollback()
        if remote_storage_saved:
            try:
                delete_document(storage_name)
            except DocumentStorageError:
                pass
        raise
    except Exception:
        db.rollback()
        if remote_storage_saved:
            try:
                delete_document(storage_name)
            except DocumentStorageError:
                pass
        raise
    finally:
        temporary.unlink(missing_ok=True)
        await file.close()


@router.get("", response_model=list[DocumentRead])
def list_documents(
    patient_id: int | None = Query(default=None, gt=0),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    query = db.query(ClinicalDocument).join(Patient).filter(
        ClinicalDocument.is_archived.is_(False), Patient.is_archived.is_(False)
    )
    if patient_id is not None:
        query = query.filter(ClinicalDocument.patient_id == patient_id)
    if user.role in {"clinician", "radiologist"}:
        query = query.join(PatientAssignment, PatientAssignment.patient_id == Patient.id).filter(
            PatientAssignment.user_id == user.id)
    return query.order_by(ClinicalDocument.id.desc()).offset(skip).limit(limit).all()


@router.get("/{document_id}", response_model=DocumentDetail)
def get_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = db.query(ClinicalDocument).options(selectinload(ClinicalDocument.pages)).join(Patient).filter(
        ClinicalDocument.id == document_id,
        ClinicalDocument.is_archived.is_(False),
        Patient.is_archived.is_(False),
    ).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    require_patient_access(db, user, document.patient_id)
    return document


@router.get("/{document_id}/download")
def download_document(document_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    document = db.query(ClinicalDocument).join(Patient).filter(
        ClinicalDocument.id == document_id,
        ClinicalDocument.is_archived.is_(False), Patient.is_archived.is_(False),
    ).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    require_patient_access(db, user, document.patient_id)
    try:
        stored = read_document(document.storage_name)
    except DocumentStorageError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if stored is None:
        raise HTTPException(status_code=404, detail="Stored document file is unavailable")
    if isinstance(stored, Path):
        return FileResponse(stored, media_type=document.media_type, filename=document.original_filename)
    return Response(content=stored, media_type=document.media_type,
                    headers={"Content-Disposition": f'attachment; filename="{document.original_filename}"'})


@router.delete("/{document_id}", response_model=DocumentRead)
def archive_document(
    document_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_roles(*EDIT_ROLES)),
):
    document = db.query(ClinicalDocument).filter(
        ClinicalDocument.id == document_id, ClinicalDocument.is_archived.is_(False)
    ).first()
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    require_patient_access(db, user, document.patient_id)
    document.is_archived = True
    record_audit(db, user_id=user.id, action="document.archived", resource_type="document", resource_id=document.id)
    db.commit()
    db.refresh(document)
    return document
