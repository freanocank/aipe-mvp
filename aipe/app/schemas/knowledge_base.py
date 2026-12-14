from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.rag import RAGSearchResult
from app.services.languages import normalize_language_code

KnowledgeBaseType = Literal["game", "l10n"]
KnowledgeScope = Literal["project_rag", "game_kb", "l10n_kb"]


def validate_kb_priorities(
    kb_scopes: list[KnowledgeScope],
    kb_priorities: dict[KnowledgeScope, int] | None,
) -> dict[KnowledgeScope, int]:
    if kb_priorities is None:
        return {scope: index for index, scope in enumerate(kb_scopes, start=1)}
    if set(kb_priorities) != set(kb_scopes):
        raise ValueError("kb_priorities 必须完整覆盖 kb_scopes")
    expected = set(range(1, len(kb_scopes) + 1))
    if set(kb_priorities.values()) != expected:
        raise ValueError("kb_priorities 必须使用唯一且连续的 1..N 排名")
    return kb_priorities


class KnowledgeFileSummary(BaseModel):
    id: str
    kb_type: KnowledgeBaseType
    filename: str
    content_type: str
    size_bytes: int = Field(ge=0)
    sha256: str
    chunks: int = Field(ge=0)
    uploaded_at: str
    source_lang: str | None = None
    target_lang: str | None = None
    # 停用后保留记录但不再参与检索；别名用于替代自动生成的文件名展示。
    disabled: bool = False
    alias: str | None = None
    display_name: str | None = None


class KnowledgeFileUpdateRequest(BaseModel):
    """就地修改知识库文件的显示名称或停用状态。"""

    alias: str | None = Field(default=None, max_length=120)
    disabled: bool | None = None

    @field_validator("alias")
    @classmethod
    def _strip_alias(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.split())
        return cleaned or None


class KnowledgeBaseSummary(BaseModel):
    kb_id: Literal["game_kb", "l10n_kb"]
    type: KnowledgeBaseType
    name: str
    collection: str
    files: list[KnowledgeFileSummary] = Field(default_factory=list)
    chunks: int = Field(ge=0)
    points_count: int = Field(default=0, ge=0)
    status: str = "unknown"
    compatible: bool = False


class KnowledgeBaseListResponse(BaseModel):
    kbs: list[KnowledgeBaseSummary]


class KnowledgeBaseUploadResponse(BaseModel):
    kb: KnowledgeBaseSummary
    file: KnowledgeFileSummary
    total_chunks: int = Field(ge=0)
    indexed: int = Field(ge=0)
    deduplicated: bool = False
    message: str = "ok"


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    question: str | None = Field(default=None, min_length=1, max_length=8000)
    kb_scopes: list[KnowledgeScope] = Field(min_length=1, max_length=3)
    kb_priorities: dict[KnowledgeScope, int] | None = None
    project_id: str | None = Field(default=None, min_length=1)
    source_lang: str | None = None
    target_lang: str | None = None
    threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("query", "question", "project_id")
    @classmethod
    def normalize_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = " ".join(value.strip().split())
        if not normalized:
            raise ValueError("字段不能为空白")
        return normalized

    @field_validator("source_lang", "target_lang")
    @classmethod
    def normalize_language(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return normalize_language_code(value, field_name=info.field_name)

    @field_validator("kb_scopes")
    @classmethod
    def unique_scopes(cls, value: list[KnowledgeScope]) -> list[KnowledgeScope]:
        if len(value) != len(set(value)):
            raise ValueError("kb_scopes 不可重复")
        return value

    @model_validator(mode="after")
    def validate_project_scope(self) -> KnowledgeSearchRequest:
        if "project_rag" in self.kb_scopes and not self.project_id:
            raise ValueError("kb_scopes 包含 project_rag 时必须传 project_id")
        if "project_rag" not in self.kb_scopes and self.project_id is not None:
            raise ValueError("project_id 仅可用于包含 project_rag 的请求")
        validate_kb_priorities(self.kb_scopes, self.kb_priorities)
        return self

    @property
    def applied_priorities(self) -> dict[KnowledgeScope, int]:
        return validate_kb_priorities(self.kb_scopes, self.kb_priorities)

    @property
    def ordered_scopes(self) -> list[KnowledgeScope]:
        priorities = self.applied_priorities
        return sorted(self.kb_scopes, key=priorities.__getitem__)


class KnowledgeSourceResult(BaseModel):
    scope: KnowledgeScope
    collection: str
    total: int = Field(ge=0)
    results: list[RAGSearchResult]


class KnowledgeSearchFailure(BaseModel):
    code: str
    message: str


class KnowledgeSearchResponse(BaseModel):
    query: str
    kb_scopes: list[KnowledgeScope]
    kb_priorities: dict[KnowledgeScope, int]
    project_id: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    total: int = Field(ge=0)
    results_by_scope: dict[KnowledgeScope, list[RAGSearchResult]]
    sources: list[KnowledgeSourceResult]
    failures: dict[KnowledgeScope, KnowledgeSearchFailure] = Field(default_factory=dict)


__all__ = [
    "KnowledgeBaseListResponse",
    "KnowledgeBaseSummary",
    "KnowledgeBaseType",
    "KnowledgeBaseUploadResponse",
    "KnowledgeFileSummary",
    "KnowledgeScope",
    "KnowledgeSearchFailure",
    "KnowledgeSearchRequest",
    "KnowledgeSearchResponse",
    "KnowledgeSourceResult",
    "validate_kb_priorities",
]
