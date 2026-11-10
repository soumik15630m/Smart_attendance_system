from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from .embedding import Embedding


class PersonBase(BaseModel):
    name: str = Field(..., min_length=2, max_length=100, examples=["John Doe"])
    employee_id: str | None = Field(None, max_length=50, examples=["EMP-001"])
    role: str = Field("employee", max_length=20)
    is_active: bool = True


class PersonCreate(PersonBase):
    embedding: Embedding


class PersonRead(PersonBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
