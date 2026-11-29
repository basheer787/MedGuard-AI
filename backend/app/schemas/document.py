from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentPageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_number: int
    extracted_text: str
    extraction_method: str
    warning: str | None


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    admission_id: int | None
    original_filename: str
    media_type: str
    file_size: int
    sha256: str
    status: str
    processing_message: str | None
    created_at: datetime


class DocumentDetail(DocumentRead):
    pages: list[DocumentPageRead]
