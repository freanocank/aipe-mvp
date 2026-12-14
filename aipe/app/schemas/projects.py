from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator, model_validator

from app.services.language_prompts import normalize_language_preferences
from app.services.languages import normalize_language_code, normalize_target_languages

_COLLECTION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    source_lang: str = Field(default="zh", min_length=2, max_length=32)
    target_lang: str | None = Field(default=None, min_length=2, max_length=32)
    target_langs: list[str] | None = Field(default=None, min_length=1, max_length=11)
    qdrant_collection: str | None = Field(default=None, max_length=128)
    language_preferences: dict[str, dict[str, str]] | None = None

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("项目名称不能为空")
        return normalized

    @field_validator("qdrant_collection")
    @classmethod
    def validate_collection(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not _COLLECTION_RE.fullmatch(normalized):
            raise ValueError("collection 名仅允许字母、数字、下划线和连字符")
        return normalized

    @model_validator(mode="after")
    def normalize_project_languages(self) -> ProjectCreateRequest:
        source_lang = normalize_language_code(self.source_lang, field_name="source_lang")
        target_lang, target_langs = normalize_target_languages(
            source_lang=source_lang,
            target_lang=self.target_lang,
            target_langs=self.target_langs,
        )
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.target_langs = list(target_langs)
        self.language_preferences = normalize_language_preferences(
            self.language_preferences,
            self.target_langs,
        )
        return self


class ProjectSummary(BaseModel):
    id: str
    name: str
    source_lang: str
    target_lang: str
    target_langs: list[str] = Field(default_factory=list)
    language_pair: str
    qdrant_collection: str | None = None
    collection_managed: bool = False
    tag_rules: list[str] = Field(default_factory=list)
    punctuation_conversions: list[str] = Field(default_factory=list)
    glossary_total: int = 0
    collection_exists: bool = False
    collection_points: int = 0
    collection_compatible: bool = False
    allow_web_search: bool = True
    language_preferences: dict[str, dict[str, str]] = Field(default_factory=dict)
    # 必须在这里显式声明：响应模型外的字段会被 Pydantic 静默丢掉（本仓库刚踩过，
    # 见 global_libraries）。None 与 [] 语义不同，不能折成一个值：
    # None = 从没设置过（回落到项目自己的 qdrant_collection），
    # [] = 用户显式一个都不勾（不要 RAG 参考）。
    rag_library_ids: list[str] | None = None

    @model_validator(mode="after")
    def fill_legacy_target_languages(self) -> ProjectSummary:
        source_lang = normalize_language_code(self.source_lang, field_name="source_lang")
        target_lang, target_langs = normalize_target_languages(
            source_lang=source_lang,
            target_lang=self.target_lang,
            target_langs=self.target_langs,
        )
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.target_langs = list(target_langs)
        self.language_preferences = normalize_language_preferences(
            self.language_preferences,
            self.target_langs,
        )
        return self


class ProjectListResponse(BaseModel):
    items: list[ProjectSummary]


class ProjectDeleteResponse(BaseModel):
    project_id: str
    project_deleted: bool
    collection: str | None = None
    collection_deleted: bool = False


class ProjectTagRulesUpdate(BaseModel):
    tag_rules: list[str] = Field(min_length=1, max_length=20)


class ProjectTagRulesResponse(BaseModel):
    project_id: str
    tag_rules: list[str]
    # Kept on this legacy response for one round-trip compatibility; the
    # dedicated endpoint below is the preferred configuration surface.
    punctuation_conversions: list[str] = Field(default_factory=list)


class ProjectPunctuationConversionsUpdate(BaseModel):
    punctuation_conversions: list[str] = Field(default_factory=list, max_length=20)


class ProjectPunctuationConversionsResponse(BaseModel):
    project_id: str
    punctuation_conversions: list[str] = Field(default_factory=list)


class ProjectRagLibrariesUpdate(BaseModel):
    """覆盖式设置项目订阅的语料库 id。

    ``library_ids`` 必填（漏传是 422），但**允许空数组**：空数组是「一个库都不勾」
    的合法语义，与「从没设置过」不同——后者才回落到项目自己的 collection。
    """

    library_ids: list[str]

    @field_validator("library_ids")
    @classmethod
    def strip_library_ids(cls, value: list[str]) -> list[str]:
        # 只去空白；空白项留给接口层报 unknown，不在这里静默丢弃，
        # 否则前端传错（比如多打了个空串）会悄无声息地变成「没勾任何库」。
        return [item.strip() for item in value]


class ProjectRagLibrariesResponse(BaseModel):
    project_id: str
    library_ids: list[str] = Field(default_factory=list)


class ProjectLanguagePreferencesUpdate(BaseModel):
    language_preferences: dict[str, dict[str, str]]


class ProjectLanguagePreferencesResponse(BaseModel):
    project_id: str
    language_preferences: dict[str, dict[str, str]]


class ProjectLanguagePromptResponse(BaseModel):
    project_id: str
    target_lang: str
    prompt: str


class CollectionSummary(BaseModel):
    name: str
    points_count: int = 0
    status: str = "unknown"
    compatible: bool = False
    bound_project_ids: list[str] = Field(default_factory=list)


class CollectionListResponse(BaseModel):
    items: list[CollectionSummary]
