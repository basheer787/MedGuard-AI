from typing import Literal

from pydantic import BaseModel, Field


class AIExecuteRequest(BaseModel):
    task: Literal["clinical_extraction", "discharge_summary", "verification", "document_qa", "evaluation"]
    prompt: str = Field(min_length=1, max_length=60_000)
    mode: Literal["automatic", "manual"] = "automatic"
    provider: str | None = Field(default=None, max_length=40)
    model: str | None = Field(default=None, max_length=160)
