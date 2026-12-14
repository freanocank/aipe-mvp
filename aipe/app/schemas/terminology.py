from pydantic import BaseModel, Field


class TermEntry(BaseModel):
    source: str = Field(..., description="源语言术语")
    target: str = Field(..., description="目标语言译法")
    category: str | None = Field(None, description="类型（角色名/地名/物品/技能...）")
    notes: str | None = Field(None, description="备注")
    # 条目来自哪张术语表；同一 source 跨表可以有多个候选，供模型按语境取舍。
    table: str | None = Field(None, description="来源术语表别名")


class TerminologyUploadResponse(BaseModel):
    total: int = Field(..., description="术语总数")
    added: int = Field(..., description="新增条数")
    updated: int = Field(..., description="更新条数")
    message: str = Field("ok", description="状态信息")
    source_lang: str | None = None
    target_lang: str | None = None


class TerminologyListResponse(BaseModel):
    total: int
    items: list[TermEntry]
    source_lang: str | None = None
    target_lang: str | None = None


class MultilingualTermEntry(BaseModel):
    source: str
    translations: dict[str, str]
    category: str | None = None
    notes: str | None = None


class MultilingualTerminologyResponse(BaseModel):
    total: int
    items: list[MultilingualTermEntry]
    counts_by_language: dict[str, int]
    missing_by_language: dict[str, int]


class TerminologyTableSummary(BaseModel):
    """一张术语表的概要（多表并存时用于并列展示）。"""

    alias: str = Field(..., description="术语表名称")
    total: int = Field(0, ge=0, description="该表条目数")


class TerminologyTablesResponse(BaseModel):
    tables: list[TerminologyTableSummary] = Field(default_factory=list)
