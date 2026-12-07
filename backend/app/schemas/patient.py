from datetime import date, datetime
from pydantic import BaseModel, ConfigDict, Field

class PatientCreate(BaseModel):
    patient_code: str = Field(min_length=2, max_length=40)
    display_name: str = Field(min_length=2, max_length=120)
    date_of_birth: date | None = None
    notes: str | None = Field(default=None, max_length=2000)

class PatientUpdate(BaseModel):
    patient_code: str | None = Field(default=None, min_length=2, max_length=40)
    display_name: str | None = Field(default=None, min_length=2, max_length=120)
    date_of_birth: date | None = None
    notes: str | None = Field(default=None, max_length=2000)

class PatientRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    patient_code: str
    display_name: str
    date_of_birth: date | None
    notes: str | None
    created_at: datetime
    is_archived: bool = False
