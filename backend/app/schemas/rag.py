from pydantic import BaseModel, Field
from typing import Literal


class EvidenceQuery(BaseModel):
    patient_id: int = Field(gt=0)
    question: str = Field(min_length=3, max_length=500)
    admission_id: int | None = Field(default=None, gt=0)
    top_k: int = Field(default=5, ge=1, le=10)
    answer_mode: Literal["evidence_only", "model_assisted"] = "evidence_only"
    routing_mode: Literal["automatic", "manual"] = "automatic"
    provider: str | None = Field(default=None, max_length=40)
    model: str | None = Field(default=None, max_length=160)


class EvidenceCitation(BaseModel):
    document_id: int
    filename: str
    patient_id: int
    page_number: int
    chunk_index: int
    snippet: str
    score: float
    extraction_method: str


class EvidenceQueryResponse(BaseModel):
    patient_id: int
    question: str
    answer: str | None
    no_answer: bool
    message: str
    retrieval_mode: str
    embedding_model: str
    citations: list[EvidenceCitation]
    answer_mode: str = "evidence_only"
    model_provider: str | None = None
    model: str | None = None
    routing_reason: str | None = None
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    fallback_used: bool = False
    estimated_cost: str | None = None
    execution_status: str = "not_requested"
