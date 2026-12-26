import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.rag import stop_background_imports
from app.api.router import api_router
from app.config import get_settings
from app.dependencies import close_runtime_services
from app.errors import EmbeddingUnavailableError, TranslationError
from app.observability import (
    RequestContextMiddleware,
    configure_logging,
    get_request_id,
    safe_exception_stack,
)
from app.schemas.capabilities import API_VERSION
from app.services.import_jobs import get_import_job_store
from app.services.project_context_service import ProjectContextError
from app.services.project_service import (
    ProjectProfileError,
    collection_in_use_by_others,
    get_project_registry,
)
from app.services.rag_library_service import adopt_collections, get_rag_library_registry
from app.services.rag_service import get_rag_service
from app.services.runtime_config import load_and_apply_on_startup
from app.utils.progress_tracker import ProgressConflictError

settings = get_settings()
configure_logging(
    service="aipe",
    environment=settings.environment,
    version=API_VERSION,
    level=settings.log_level,
    log_format=settings.log_format,
)
logger = logging.getLogger("yanyun-ai-translate")


def _error_payload(detail, *, code: str, message: str, details=None) -> dict:
    error = {
        "code": code,
        "message": message,
        "request_id": get_request_id(),
    }
    if details is not None:
        error["details"] = details
    return {"detail": detail, "error": error}


async def _adopt_legacy_project_collections() -> None:
    """把历史项目的语料库纳管成具名库。

    在那之前它们只写在项目档案的 ``qdrant_collection`` 里，没进库表——所以没有
    名字可改，也没法被别的项目勾选。只写注册表，**数据一条不搬**；幂等，每次
    启动跑一遍即可。任何失败都只记日志：纳管是锦上添花，不该拦住服务启动。
    """
    try:
        profiles = get_project_registry().list()
    except (OSError, RuntimeError, ValueError):
        logger.warning("读取项目档案失败，跳过语料库纳管", exc_info=True)
        return
    if not profiles:
        return
    try:
        existing = {item["name"] for item in await get_rag_service().list_collections()}
    except Exception:
        # 纳管是可选的启动步骤，Qdrant 调用失败时保留注册表原状。
        logger.warning("读取 Qdrant 集合失败，跳过语料库纳管（下次启动会重试）", exc_info=True)
        return

    pairs = [
        (profile.game or profile.name or project_id, profile.qdrant_collection or "")
        for project_id, profile in profiles
    ]
    owners = {
        profile.qdrant_collection: project_id
        for project_id, profile in profiles
        if profile.collection_managed and profile.qdrant_collection
        and not collection_in_use_by_others(profiles, project_id, profile.qdrant_collection)
    }
    try:
        adopted = adopt_collections(pairs, existing_collections=existing, owner_by_collection=owners)
        # Existing registrations can also be shared through the library id.
        libraries = get_rag_library_registry()
        for library in libraries.list():
            owner = owners.get(library.collection)
            if owner and not library.owner_project_id and not collection_in_use_by_others(
                profiles, owner, library.collection, library.id
            ):
                libraries.claim_project_collection(library.collection, owner)
        if adopted:
            logger.info(
                "已纳管 %d 个历史项目语料库: %s",
                len(adopted),
                "、".join(item.display_name for item in adopted),
            )
    except (OSError, RuntimeError, ValueError):
        logger.warning("语料库注册表不可用，下次启动时继续纳管", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 运行时配置覆盖必须先于其它初始化生效：容器 restart 不会重读 env_file，
    # 这里读回上次 PUT 落盘的覆盖值，否则重启后线上会悄悄退回 .env 里的旧模型。
    applied = load_and_apply_on_startup()
    settings = get_settings()
    logger.info(
        "启动 yanyun-ai-translate | provider=%s model=%s qdrant=%s:%s",
        settings.llm_provider,
        settings.llm_model,
        settings.qdrant_host,
        settings.qdrant_port,
    )
    if applied:
        # 只记键名：覆盖值里可能含 API Key。
        logger.info("已应用运行时配置覆盖: %s", ", ".join(sorted(applied)))
    # 上次运行遗留的活动入库任务不会自己恢复，标记为 interrupted，
    # 否则前端会一直显示「进行中」。
    recovered = get_import_job_store().mark_interrupted()
    if recovered:
        logger.warning("启动时回收中断的 RAG 入库任务: %d 个", recovered)
    try:
        await _adopt_legacy_project_collections()
        yield
    finally:
        try:
            await stop_background_imports()
        finally:
            await close_runtime_services()
        logger.info("关闭 yanyun-ai-translate")


app = FastAPI(
    title="AIPE 游戏本地化服务",
    description="多项目、多语言翻译、项目上下文、术语、共享语料与知识库",
    version=API_VERSION,
    lifespan=lifespan,
)

app.add_middleware(RequestContextMiddleware, service="aipe")

app.include_router(api_router)


@app.exception_handler(EmbeddingUnavailableError)
async def embedding_unavailable_error_handler(
    request: Request, exc: EmbeddingUnavailableError
) -> JSONResponse:
    logger.error(
        "embedding_unavailable",
        extra={
            "event": "embedding_unavailable",
            "error_code": "embedding_unavailable",
            "exception_stack": safe_exception_stack(exc),
        },
    )
    detail = {
        "code": "embedding_unavailable",
        "message": "无法连接 Embedding 服务，请检查容器的 DNS、网络或代理配置",
        "request_id": get_request_id(),
        "endpoint": exc.endpoint,
    }
    return JSONResponse(
        status_code=503,
        content=_error_payload(
            detail,
            code="embedding_unavailable",
            message="无法连接 Embedding 服务，请检查容器的 DNS、网络或代理配置",
            details={"endpoint": exc.endpoint},
        ),
    )


@app.exception_handler(TranslationError)
async def translation_error_handler(request: Request, exc: TranslationError) -> JSONResponse:
    logger.error(
        "translation_failed",
        extra={
            "event": "translation_failed",
            "error_code": "translation_failed",
            "exception_stack": safe_exception_stack(exc),
        },
    )
    detail = {
        "code": "translation_failed",
        "message": "翻译处理失败",
        "request_id": get_request_id(),
    }
    return JSONResponse(
        status_code=500,
        content=_error_payload(
            detail,
            code="translation_failed",
            message="翻译处理失败",
        ),
    )


@app.exception_handler(ProjectContextError)
@app.exception_handler(ProjectProfileError)
async def project_resource_error_handler(request: Request, exc: ProjectProfileError | ProjectContextError) -> JSONResponse:
    # Project files may contain internal paths, character names and client text.
    logger.warning("Invalid project resource type=%s", type(exc).__name__)
    message = "项目资料缺失或格式无效，请检查项目配置、术语表、风格指南和语境文件"
    return JSONResponse(
        status_code=400,
        content=_error_payload(message, code="project_resource_invalid", message=message),
    )


@app.exception_handler(ProgressConflictError)
async def progress_conflict_handler(request: Request, exc: ProgressConflictError) -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content=_error_payload(str(exc), code="progress_conflict", message=str(exc)),
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail
    code = f"http_{exc.status_code}"
    message = detail if isinstance(detail, str) else "请求处理失败"
    details = None
    if isinstance(detail, dict):
        if isinstance(detail.get("code"), str):
            code = detail["code"]
        if isinstance(detail.get("message"), str):
            message = detail["message"]
        details = {
            key: value
            for key, value in detail.items()
            if key not in {"code", "message", "request_id"}
        } or None
    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content=_error_payload(
            detail,
            code=code,
            message=message,
            details=details,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Pydantic includes the full request body for model-level errors. Do not
    # echo customer documents, credentials or non-serializable input values.
    details = [
        {key: error[key] for key in ("loc", "msg", "type") if key in error}
        for error in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content=_error_payload(
            {
                "code": "validation_failed",
                "message": "请求参数校验失败",
                "request_id": get_request_id(),
                "details": details,
            },
            code="validation_failed",
            message="请求参数校验失败",
            details=details,
        ),
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled error type=%s",
        type(exc).__name__,
        extra={
            "event": "unhandled_exception",
            "error_code": "internal_error",
            "exception_stack": safe_exception_stack(exc),
        },
    )
    detail = {
        "code": "internal_error",
        "message": "AI 服务内部错误",
        "request_id": get_request_id(),
    }
    return JSONResponse(
        status_code=500,
        content=_error_payload(
            detail,
            code="internal_error",
            message="AI 服务内部错误",
        ),
    )


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "service": "yanyun-ai-translate",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
