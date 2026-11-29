from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AdmissionStatus = Literal["open", "discharged", "cancelled"]


class AdmissionCreate(BaseModel):
    patient_id: int = Field(gt=0)
    admission_reference: str = Field(min_length=2, max_length=50)
    department: str | None = Field(default=None, max_length=120)
    admission_date: date | None = None
    discharge_date: date | None = None
    status: AdmissionStatus = "open"

    @model_validator(mode="after")
    def check_dates(self):
        if self.admission_date and self.discharge_date and self.discharge_date < self.admission_date:
            raise ValueError("discharge_date cannot be earlier than admission_date")
        if self.status == "discharged" and self.discharge_date is None:
            raise ValueError("A discharged admission requires discharge_date")
        return self


class AdmissionUpdate(BaseModel):
    admission_reference: str | None = Field(default=None, min_length=2, max_length=50)
    department: str | None = Field(default=None, max_length=120)
    admission_date: date | None = None
    discharge_date: date | None = None
    status: AdmissionStatus | None = None


class AdmissionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    admission_reference: str
    department: str | None
    admission_date: date | None
    discharge_date: date | None
    status: str
    created_at: datetime
