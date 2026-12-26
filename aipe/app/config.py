from functools import lru_cache
from typing import Literal

from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_RAG_THRESHOLD = 0.85
MAX_RAG_TOP_K = 10
MAX_BATCH_SIZE = 500
MIN_KB_CHUNK_SIZE = 200


class Settings(BaseSettings):
    environment: str = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    # 运行时配置接口（/api/v1/config）的写操作口令，由环境变量 CONFIG_ADMIN_TOKEN 注入。
    # 默认空字符串表示写接口整体关闭（fail closed）：未配置时 PUT / DELETE 一律返回
    # 503 config_write_disabled，绝不允许「没配 token 就等于谁都能改线上模型」。
    # 只在进程启动时读取，不能通过运行时接口修改自己（否则等于自提权）。
    config_admin_token: str = ""

    # LLM (OpenAI-compatible)
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_temperature: float = 0.3
    llm_timeout: PositiveFloat = 60.0
    llm_max_retries: NonNegativeInt = 5
    chat_first_token_timeout: PositiveFloat = 15.0
    chat_idle_timeout: PositiveFloat = 30.0
    chat_total_timeout: PositiveFloat = 120.0

    # Embedding (OpenAI-compatible)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = Field(None, ge=1, le=65536)
    embedding_api_key: str = ""
    embedding_base_url: str | None = None
    embedding_timeout: PositiveFloat = 30.0

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "yanyun_corpus"

    # Project profiles
    term_profiles_dir: str | None = None
    projects_dir: str = "./data/projects"
    default_project: str | None = None

    # RAG (hybrid: dense + BM25 + RRF)
    # rag_threshold 仅作用在 dense 路召回（RRF 融合分与 cosine 不可比，故不在融合后过滤）。
    rag_global_collection: str | None = None
    rag_special_collection: str | None = None
    rag_game_kb_collection: str = "langlobal_game_kb"
    rag_l10n_kb_collection: str = "langlobal_l10n_kb"
    rag_threshold: float = Field(DEFAULT_RAG_THRESHOLD, ge=0, le=1)
    rag_top_k: int = Field(3, ge=1, le=MAX_RAG_TOP_K)
    rag_search_timeout: PositiveFloat = 8.0
    rag_dense_prefetch: PositiveInt = 20  # dense 召回送入 RRF 的候选数
    rag_sparse_prefetch: PositiveInt = 20  # sparse(BM25) 召回送入 RRF 的候选数

    # Batch
    batch_size: int = Field(50, ge=1, le=MAX_BATCH_SIZE)
    max_concurrent: PositiveInt = 5
    batch_sleep: NonNegativeFloat = 0.5

    # RAG 语料入库：每批 embedding 的行数，以及同时在飞的批次数。
    # 远端 embedding 网关单次调用约 1~16 秒，串行入库只有约 16 行/秒，
    # 大语料会跑成几十分钟并撞上上层超时；并发 + 更大批次是主要提速手段。
    # 生产实测：64 行/批 + 12 并发约 134 行/秒；16 并发反而降到 104 行/秒。
    rag_ingest_batch_size: PositiveInt = 64
    rag_ingest_concurrency: PositiveInt = 12

    # 异步入库存档（job）：开启后，超过阈值的语料上传会在数秒内返回 job_id，
    # 由后台任务继续入库，前端轮询 /rag/imports/{job_id} 显示进度。
    # 阈值为 0 或负数时，auto 模式一律走异步；rag_async_enabled=False 时全部退回同步。
    rag_async_enabled: bool = True
    rag_async_row_threshold: int = 5000

    # 结构聚类（整组翻译路径）：把句式高度相似的句子合并成一次 LLM 调用，
    # 强制使用同一英文模板，保证一致性。
    # cluster_enabled=False 时退回旧的"逐句翻译"模式。
    cluster_enabled: bool = True
    cluster_pair_threshold: float = Field(0.4, ge=0, le=1)  # 成对前后缀相似度合并阈值（粗筛）
    cluster_min_coverage: float = Field(0.5, ge=0, le=1)  # 整组公共前后缀覆盖率门槛（细筛，防假阳性）
    cluster_max_group_size: PositiveInt = 10  # 单次整组 LLM 调用的最大句数

    # 外部 Web 搜索（博查 / Bocha）—— 在 RAG 弱召回 + 术语未命中时调用，
    # 把公开网页摘要作为低优先级参考段注入 prompt。
    # 默认关闭（web_search_enabled=False）；接口层还有 enable_web_search 二级开关。
    web_search_enabled: bool = False
    bocha_api_key: str = ""
    bocha_endpoint: str = "https://api.bocha.cn/v1/web-search"
    bocha_count: PositiveInt = 8
    bocha_summary: bool = True
    bocha_timeout: PositiveFloat = 8.0
    bocha_max_retries: NonNegativeInt = 1
    web_search_max_concurrent: PositiveInt = 4
    web_search_dense_threshold: float = Field(0.6, ge=0, le=1)  # dense top1 < 该值才视为弱召回
    web_search_max_snippets: PositiveInt = 3  # 注入 prompt 的 snippet 上限
    web_search_snippet_max_chars: PositiveInt = 300  # 单条 snippet 截断长度
    web_search_cache_dir: str = "./data/cache/web_search"
    web_search_cache_enabled: bool = True

    # 多模态视觉分析（用于 Web 搜索配图，复用 llm_api_key / llm_base_url）
    # 默认值**必须**是空字符串，不能写具体模型名：视觉链路复用 llm_base_url /
    # llm_api_key，任何写死的默认模型（历史默认值 qwen3.6-plus）都会打到
    # DeepSeek 这类不提供该模型的网关上，请求必然失败（见缺口分析 5.7）。
    # 留空表示「与主 LLM 同源」，由 VisionService 回落到 llm_model；
    # 显式设置 VISION_MODEL 时才以显式值为准。
    vision_model: str = ""

    # Paths
    data_dir: str = "./data"
    progress_dir: str = "./data/progress"

    # Browser-facing upload safety (the Integration API enforces the same limits).
    upload_max_bytes: PositiveInt = 100_000_000
    upload_max_rows: PositiveInt = 50_000
    kb_chunk_size: int = Field(1000, ge=MIN_KB_CHUNK_SIZE)
    kb_chunk_overlap: NonNegativeInt = 120
    kb_max_extracted_chars: PositiveInt = 2_000_000
    kb_max_chunks: PositiveInt = 5000

    @model_validator(mode="after")
    def validate_chunk_overlap(self):
        if self.kb_chunk_overlap >= self.kb_chunk_size:
            raise ValueError("kb_chunk_overlap 必须小于 kb_chunk_size")
        return self

    model_config = SettingsConfigDict(
        allow_inf_nan=False,
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
