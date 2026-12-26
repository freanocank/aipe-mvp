from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from app.services.languages import normalize_language_code
from app.services.rag_library_service import RAGLibraryError, normalize_library_name

# 优先级越小 = 质量越高；未知状态统一 99
PRIORITY_RANK: dict[str, int] = {
    "Designer Reviewed": 1,
    "CQA_Done": 2,
    "Done_LQA edited": 3,
    "Done": 4,
}

# 排序权重：adjusted_score = raw_score × weight
# 高质量语料在分数接近时自然排到前面，但不会完全压制高相似度的低质量条目
PRIORITY_WEIGHT: dict[str, float] = {
    "Designer Reviewed": 1.00,
    "CQA_Done": 0.97,
    "Done_LQA edited": 0.94,
    "Done": 0.90,
}
_DEFAULT_WEIGHT = 0.85


def status_to_rank(status: str | None) -> int:
    if not status:
        return 99
    return PRIORITY_RANK.get(status.strip(), 99)


def status_to_weight(status: str | None) -> float:
    if not status:
        return _DEFAULT_WEIGHT
    return PRIORITY_WEIGHT.get(status.strip(), _DEFAULT_WEIGHT)


class CorpusEntry(BaseModel):
    source: str = Field(..., description="源语言原文")
    target: str = Field(..., description="目标语言译文")
    context: str | None = Field(None, description="上下文/场景说明")
    status: str | None = Field(
        None, description="审校状态，如 Designer Reviewed / CQA_Done 等"
    )
    idempotency_key: str | None = Field(
        None,
        max_length=500,
        description="可选稳定条目标识；知识库分块用于避免不同文件的同文碰撞",
    )
    metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict,
        description="知识库文件、页码、分块序号等来源元数据",
    )


class RAGSearchRequest(BaseModel):
    query: str = Field(..., description="检索原文")
    threshold: float | None = Field(None, ge=0.0, le=1.0)
    top_k: int = Field(3, ge=1, le=10)
    collection: str | None = Field(None, description="仅用于旧版兼容；与 scope 互斥")
    scope: Literal["global", "project", "special"] | None = Field(
        None,
        description="检索库作用域；不填时保留旧版 collection 语义",
    )
    project_id: str | None = Field(None, description="scope=project 时必填")
    library_id: str | None = Field(None, description="scope=special 时选择的专项库 ID")
    source_lang: str | None = Field(None, description="源语言代码")
    target_lang: str | None = Field(None, description="目标语言代码")

    @field_validator("source_lang", "target_lang")
    @classmethod
    def normalize_rag_language(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return normalize_language_code(value, field_name=info.field_name)

    @model_validator(mode="after")
    def validate_scope_contract(self) -> "RAGSearchRequest":
        if self.scope is not None and self.collection is not None:
            raise PydanticCustomError(
                "rag_scope_collection_conflict",
                "collection 仅适用于未传 scope 的旧版请求",
            )
        has_project_id = bool(self.project_id and self.project_id.strip())
        if self.scope == "project" and not has_project_id:
            raise PydanticCustomError(
                "rag_project_required",
                "scope=project 时必须传 project_id",
            )
        if self.scope != "project" and self.project_id is not None:
            raise PydanticCustomError(
                "rag_project_scope_conflict",
                "project_id 仅适用于 scope=project",
            )
        if self.scope != "special" and self.library_id is not None:
            raise PydanticCustomError(
                "rag_library_scope_conflict", "library_id 仅适用于 scope=special"
            )
        return self


class RAGSearchResult(BaseModel):
    source: str = Field(..., description="参考原文")
    target: str = Field(..., description="参考译文")
    score: float = Field(..., description="RRF 融合检索排序分")
    similarity: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="候选 dense 向量与查询向量的 cosine 相似度",
    )
    status: str | None = Field(None, description="该条语料的审校状态")
    content: str | None = Field(None, description="知识库文档分块正文")
    context: str | None = Field(None, description="上下文或章节信息")
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class RAGSearchResponse(BaseModel):
    query: str
    scope: Literal["global", "project", "special"] | None = None
    project_id: str | None = None
    library_id: str | None = None
    library_name: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    total: int
    results: list[RAGSearchResult]


class CorpusUploadResponse(BaseModel):
    collection: str | None = None
    total: int = Field(..., description="本次上传总条数")
    indexed: int = Field(..., description="成功入库条数")
    message: str = Field("ok")
    # 异步入库：提交成功但尚未跑完时返回 job_id 与状态，客户端据此轮询进度。
    job_id: str | None = None
    status: str | None = None


class ImportJobError(BaseModel):
    code: str
    message: str


class ImportJobResponse(BaseModel):
    job_id: str
    status: Literal[
        "queued", "running", "succeeded", "failed", "canceled", "interrupted"
    ]
    collection: str
    project_id: str | None = None
    scope: str | None = None
    library_name: str | None = None
    filename: str = ""
    source_lang: str | None = None
    target_lang: str | None = None
    total: int = 0
    done: int = 0
    percent: float = 0.0
    batch_size: int = 0
    concurrency: int = 0
    throughput_rows_per_second: float | None = None
    eta_seconds: int | None = None
    created_at: str | None = None
    started_at: str | None = None
    updated_at: str | None = None
    finished_at: str | None = None
    error: ImportJobError | None = None


class ImportJobListResponse(BaseModel):
    items: list[ImportJobResponse] = Field(default_factory=list)
    total: int = 0


class RAGLibrarySummary(BaseModel):
    owner_project_id: str | None = None
    id: str
    name: str
    scope: Literal["global", "special"]
    collection: str
    points_count: int = 0
    status: str = "unknown"
    compatible: bool = False
    # 停用后保留注册记录但不再参与检索；别名替代默认库名展示。
    disabled: bool = False
    alias: str | None = None
    display_name: str | None = None


class RAGLibraryUpdateRequest(BaseModel):
    """就地修改 RAG 库的显示名称或停用状态。"""

    alias: str | None = Field(default=None, max_length=120)
    disabled: bool | None = None

    @field_validator("alias")
    @classmethod
    def _strip_alias(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # Preserve the wire limit for padded input and apply the stored-name limit after folding spaces.
        if not value.strip():
            return None
        try:
            return normalize_library_name(value)
        except RAGLibraryError as exc:
            raise ValueError(str(exc)) from exc


class RAGLibraryListResponse(BaseModel):
    # 兼容旧前端：global 曾经是单例，所以这里仍给出「第一个」。
    global_library: RAGLibrarySummary | None = None
    special_libraries: list[RAGLibrarySummary] = Field(default_factory=list)
    # global 不再是单例（每次上传都可以是一个具名库），所以另外给出完整列表，
    # 供「这个项目绑的是哪一个」这类按 collection 反查的场景使用。
    global_libraries: list[RAGLibrarySummary] = Field(default_factory=list)


class RAGLibraryUploadResponse(BaseModel):
    library: RAGLibrarySummary
    total: int
    indexed: int
    message: str
    # 异步入库：提交成功但尚未跑完时返回 job_id 与状态。
    job_id: str | None = None
    status: str | None = None
