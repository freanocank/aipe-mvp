from pydantic import BaseModel, Field


class EditableDocument(BaseModel):
    filename: str
    content: str
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
    recovered: bool = False


class DocumentContentUpdate(BaseModel):
    content: str = Field(min_length=1)  # UTF-8 byte limit is enforced by the endpoint.
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
