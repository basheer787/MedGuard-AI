from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SummaryCitation(BaseModel):
    source_type: Literal["document_page", "patient_record", "admission_record"] = "document_page"
    document_id: int | None = None
    filename: str
    page_number: int | None = Field(default=None, ge=1)
    chunk_index: int = Field(ge=0)


class EvidenceStatement(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    citations: list[SummaryCitation] = Field(min_length=1, max_length=10)


class DischargeSummaryContent(BaseModel):
    patient_information: list[EvidenceStatement] = Field(default_factory=list)
    admission_details: list[EvidenceStatement] = Field(default_factory=list)
    discharge_date: list[EvidenceStatement] = Field(default_factory=list)
    diagnoses: list[EvidenceStatement] = Field(default_factory=list)
    presenting_complaints: list[EvidenceStatement] = Field(default_factory=list)
    relevant_history: list[EvidenceStatement] = Field(default_factory=list)
    hospital_course: list[EvidenceStatement] = Field(default_factory=list)
    investigations: list[EvidenceStatement] = Field(default_factory=list)
    procedures_and_treatments: list[EvidenceStatement] = Field(default_factory=list)
    medications: list[EvidenceStatement] = Field(default_factory=list)
    discharge_instructions: list[EvidenceStatement] = Field(default_factory=list)
    follow_up: list[EvidenceStatement] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    review_status: Literal["draft", "in_review", "approved", "rejected", "revision_requested"] = "draft"


class SummaryGenerate(BaseModel):
    patient_id: int = Field(gt=0)
    admission_id: int | None = Field(default=None, gt=0)
    mode: Literal["evidence_only", "model"] = "evidence_only"
    routing_mode: Literal["automatic", "manual"] = "automatic"
    provider: str | None = None
    model: str | None = None


class SummaryUpdate(BaseModel):
    content: DischargeSummaryContent


class SummaryReview(BaseModel):
    action: Literal["approve", "reject", "request_revision"]
    note: str = Field(min_length=3, max_length=2000)


class SummaryVerify(BaseModel):
    routing_mode: Literal["automatic", "manual"] = "automatic"
    provider: str | None = Field(default=None, min_length=2, max_length=40)
    model: str | None = Field(default=None, min_length=2, max_length=160)


class SummaryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_id: int
    admission_id: int | None
    created_by: int
    reviewed_by: int | None
    content: DischargeSummaryContent
    verification: list[dict]
    status: str
    version: int
    generation_mode: str
    generation_provider: str | None
    generation_model: str | None
    generation_reason: str | None
    generation_latency_ms: int
    generation_input_tokens: int | None
    generation_output_tokens: int | None
    generation_fallback_used: bool
    generation_cost_estimate: str
    review_note: str | None
    created_at: datetime
    updated_at: datetime
