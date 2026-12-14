from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.services.languages import normalize_language_code

ChatPromptPreset = Literal[
    "general",
    "review",
    "rewrite",
    "terminology",
    "terminology_check",
    "tone",
]


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=24_000)


class ChatContextSegment(BaseModel):
    row_id: int | None = None
    source: str = Field(default="", max_length=10_000)
    target: str = Field(default="", max_length=10_000)


class ChatStreamRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8_000)
    prompt_preset: ChatPromptPreset = "general"
    project_id: str | None = Field(default=None, max_length=200)
    source_lang: str
    target_lang: str
    source: str = Field(default="", max_length=10_000)
    target: str = Field(default="", max_length=10_000)
    segments: list[ChatContextSegment] = Field(default_factory=list, max_length=50)
    references: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    references_by_scope: dict[str, list[dict[str, Any]]] | None = None
    web_results: list[dict[str, Any]] = Field(default_factory=list, max_length=10)
    terminology_evidence: dict[str, Any] | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list, max_length=20)

    @field_validator("message")
    @classmethod
    def normalize_message(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("message 不能为空")
        return normalized

    @field_validator("project_id")
    @classmethod
    def normalize_project_id(cls, value: str | None) -> str | None:
        normalized = value.strip() if value else ""
        return normalized or None

    @field_validator("source_lang", "target_lang")
    @classmethod
    def normalize_language(cls, value: str, info) -> str:
        return normalize_language_code(value, field_name=info.field_name)


class ChatStreamMeta(BaseModel):
    type: Literal["meta"] = "meta"
    mode: Literal["provider", "demo"]
    provider: str
    model: str
    provider_content: str
    prompt_version: Literal["chat-v1"] = "chat-v1"


class ChatStreamChunk(BaseModel):
    type: Literal["chunk"] = "chunk"
    content: str = Field(min_length=1)


class ChatStreamDone(BaseModel):
    type: Literal["done"] = "done"


class ChatStreamError(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
    request_id: str | None = None
