from __future__ import annotations

import asyncio
import logging
from typing import Literal

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.errors import TranslationError
from app.schemas.projects import CollectionListResponse, CollectionSummary
from app.schemas.rag import (
    CorpusEntry,
    CorpusUploadResponse,
    ImportJobListResponse,
    ImportJobResponse,
    RAGLibraryListResponse,
    RAGLibrarySummary,
    RAGLibraryUpdateRequest,
    RAGLibraryUploadResponse,
    RAGSearchRequest,
    RAGSearchResponse,
)
from app.services.import_jobs import (
    ImportJob,
    ImportJobStore,
    get_import_job_store,
    utc_now,
)
from app.services.languages import (
    LanguageContractError,
    resolve_optional_language_pair,
    resolve_project_language_pair,
)
from app.services.project_service import (
    ProjectProfileError,
    ProjectResourceManager,
    get_project_resource_manager,
)
from app.services.rag_library_service import (
    RAGLibraryError,
    get_rag_library_registry,
    resolve_collections,
)
from app.services.rag_service import RAGService, get_rag_service
from app.utils.file_parser import CorpusParseError, parse_corpus_bytes

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])


_ALLOWED_SUFFIX = {".xlsx", ".xls", ".csv", ".json", ".tmx"}
_ALLOWED_MODES = {"sync", "async", "auto"}

# 后台入库任务需要保持强引用，否则可能被 GC 回收导致任务中断。
_background_imports: set[asyncio.Task] = set()


def _resolve_import_mode(mode: str, *, total: int, settings: Settings) -> Literal["sync", "async"]:
    """把 sync/async/auto 解析成实际模式；``auto`` 按行数阈值决定。"""
    if not settings.rag_async_enabled:
        return "sync"
    if mode == "sync":
        return "sync"
    if mode == "async":
        return "async"
    threshold = settings.rag_async_row_threshold
    if threshold <= 0:
        return "async"
    return "async" if total > threshold else "sync"


async def _run_import_job(
    job: ImportJob,
    *,
    entries: list[CorpusEntry],
    svc: RAGService,
    store: ImportJobStore,
    library=None,
    registry=None,
) -> None:
    """后台执行入库并逐批推进 job 进度；任何异常都必须落到终态。"""
    job.status = "running"
    job.started_at = utc_now()
    job.touch()
    store.save(job)

    def _progress(done: int, total: int) -> None:
        job.done = min(done, total)
        job.touch()
        store.save(job)

    try:
        indexed = await svc.index(
            entries,
            collection=job.collection,
            source_lang=job.source_lang,
            target_lang=job.target_lang,
            progress_cb=_progress,
        )
        job.done = max(job.done, min(indexed, job.total))
        job.finish("succeeded")
    except asyncio.CancelledError:
        job.finish(
            "canceled",
            error={"code": "import_canceled", "message": "入库任务已取消"},
        )
        raise
    except TranslationError as exc:
        job.finish(
            "failed",
            error={"code": "embedding_failed", "message": str(exc)[:500]},
        )
    except Exception as exc:  # noqa: BLE001 - 后台任务必须落终态，否则页面永远转圈
        logger.exception("RAG 异步入库失败: job=%s", job.job_id)
        job.finish(
            "failed",
            error={"code": "import_failed", "message": str(exc)[:500]},
        )
    finally:
        store.save(job)
        logger.info(
            "RAG 异步入库结束: job=%s status=%s done=%d/%d collection=%s",
            job.job_id,
            job.status,
            job.done,
            job.total,
            job.collection,
        )


def _spawn_import_job(job: ImportJob, **kwargs) -> None:
    task = asyncio.create_task(_run_import_job(job, **kwargs))
    _background_imports.add(task)
    task.add_done_callback(_background_imports.discard)


def _raise_import_in_progress(store: ImportJobStore, collection: str) -> None:
    active = store.active_for_collection(collection)
    job_id = active.job_id if active is not None else "unknown"
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail={
            "code": "import_in_progress",
            "message": (
                f"该语料库已有入库任务正在进行（{job_id}），"
                "请等待完成后再上传"
            ),
        },
    )


async def _read_corpus_upload(
    file: UploadFile,
    settings: Settings,
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> tuple[str, list[CorpusEntry]]:
    filename = file.filename or "uploaded"
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in _ALLOWED_SUFFIX:
        raise HTTPException(status_code=400, detail=f"不支持的语料格式: {suffix or '<无扩展名>'}（仅支持 .xlsx/.xls/.csv/.json/.tmx）")
    try:
        content = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.upload_max_bytes:
        raise HTTPException(status_code=413, detail={"code": "upload_too_large", "message": f"文件不得超过 {settings.upload_max_bytes / 1_000_000:g} MB"})
    try:
        parsed = parse_corpus_bytes(
            content,
            filename,
            source_lang=source_lang,
            target_lang=target_lang,
        )
    except CorpusParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not parsed:
        raise HTTPException(status_code=400, detail="语料为空或全部行无效")
    if len(parsed) > settings.upload_max_rows:
        raise HTTPException(status_code=413, detail={"code": "upload_too_many_rows", "message": "RAG 条目超过安全上限"})
    return filename, [CorpusEntry(**row) for row in parsed]


async def _library_list_response(svc: RAGService) -> RAGLibraryListResponse:
    """构建 RAG 库列表响应；改名/停用/删除后复用同一份投影逻辑。"""

    registry = get_rag_library_registry()
    try:
        collections = {item["name"]: item for item in await svc.list_collections()}
        libraries = registry.list()
    except RAGLibraryError as exc:
        raise HTTPException(status_code=500, detail={"code": "rag_library_registry_invalid", "message": str(exc)}) from exc
    summaries = []
    for library in libraries:
        collection = collections.get(library.collection, {})
        summaries.append(RAGLibrarySummary(
            **library.__dict__, display_name=library.display_name,
            points_count=collection.get("points_count", 0),
            status=collection.get("status", "missing"), compatible=collection.get("compatible", False),
        ))
    globals_ = sorted(
        (item for item in summaries if item.scope == "global"),
        key=lambda item: item.display_name.casefold(),
    )
    return RAGLibraryListResponse(
        global_library=globals_[0] if globals_ else None,
        global_libraries=globals_,
        special_libraries=sorted((item for item in summaries if item.scope == "special"), key=lambda item: item.name.casefold()),
    )


@router.get("/libraries", response_model=RAGLibraryListResponse, summary="列出全局与专项 RAG 库")
async def list_libraries(svc: RAGService = Depends(get_rag_service)) -> RAGLibraryListResponse:
    return await _library_list_response(svc)


@router.patch(
    "/libraries/{library_id}",
    response_model=RAGLibraryListResponse,
    summary="重命名（别名）或停用某个 RAG 库",
)
async def update_rag_library(
    library_id: str,
    request: RAGLibraryUpdateRequest,
    svc: RAGService = Depends(get_rag_service),
) -> RAGLibraryListResponse:
    registry = get_rag_library_registry()
    try:
        registry.update(
            library_id,
            alias=request.alias,
            disabled=request.disabled,
            # alias 显式传 null 才是「恢复默认名」；字段缺席是「不改名」。
            clear_alias="alias" in request.model_fields_set and request.alias is None,
        )
    except RAGLibraryError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "rag_library_not_found", "message": str(exc)},
        ) from exc
    return await _library_list_response(svc)


@router.delete(
    "/libraries/{library_id}",
    response_model=RAGLibraryListResponse,
    summary="删除语料库并清理项目订阅",
)
async def delete_rag_library(
    library_id: str,
    svc: RAGService = Depends(get_rag_service),
    resources: ProjectResourceManager = Depends(get_project_resource_manager),
) -> RAGLibraryListResponse:
    registry = get_rag_library_registry()
    library = next((item for item in registry.list() if item.id == library_id), None)
    if library is None:
        raise HTTPException(404, detail={"code": "rag_library_not_found", "message": "RAG 库不存在"})
    if get_import_job_store().active_for_collection(library.collection):
        raise HTTPException(409, detail={"code": "rag_library_importing", "message": "此语料库正在导入，请等待导入完成后再删除"})
    # Delete vectors first; a storage failure must leave the library discoverable
    # so the user can retry. Newly uploaded libraries own rag_<id>, including
    # global ones. Adopted legacy global collections retain their source data.
    if library.scope == "special" or library.collection == f"rag_{library.id}":
        await svc.delete_collection(library.collection)
    for project_id, profile in resources.registry.list():
        if profile.rag_library_ids is not None and library_id in profile.rag_library_ids:
            resources.registry.update_rag_library_ids(project_id, [item for item in profile.rag_library_ids if item != library_id])
        elif profile.rag_library_ids is None and profile.qdrant_collection == library.collection:
            resources.registry.update_rag_library_ids(project_id, [])
    try:
        library = registry.delete(library_id)
    except RAGLibraryError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "rag_library_not_found", "message": str(exc)},
        ) from exc
    return await _library_list_response(svc)


@router.post("/libraries/upload", response_model=RAGLibraryUploadResponse, summary="创建或追加全局/专项 RAG 库")
async def upload_library(
    scope: Literal["global", "special"] = Form(...),
    name: str = Form(..., min_length=1, max_length=100),
    project_id: str | None = Form(None),
    source_lang: str | None = Form(None, description="源语言代码"),
    target_lang: str | None = Form(None, description="目标语言代码"),
    mode: Literal["sync", "async", "auto"] = Form(
        "auto",
        description="入库方式：sync 同步等待、async 立即返回 job_id、auto 按行数阈值决定",
    ),
    file: UploadFile = File(...),
    svc: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
) -> RAGLibraryUploadResponse:
    try:
        resolved_source_lang, resolved_target_lang = resolve_optional_language_pair(
            source_lang,
            target_lang,
        )
    except LanguageContractError as exc:
        raise HTTPException(status_code=400, detail=exc.to_detail()) from exc
    if resolved_source_lang is None and resolved_target_lang is None:
        resolved_source_lang, resolved_target_lang = "zh", "en"
    filename, entries = await _read_corpus_upload(
        file,
        settings,
        source_lang=resolved_source_lang,
        target_lang=resolved_target_lang,
    )
    registry = get_rag_library_registry()
    try:
        library, _ = registry.prepare(scope, name, owner_project_id=project_id)
    except RAGLibraryError as exc:
        raise HTTPException(status_code=400, detail={"code": "rag_library_invalid", "message": str(exc)}) from exc

    store = get_import_job_store()
    if _resolve_import_mode(mode, total=len(entries), settings=settings) == "async":
        job = store.create_if_idle(
            collection=library.collection,
            scope=scope,
            project_id=project_id,
            library_name=library.name,
            filename=filename,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
            total=len(entries),
            batch_size=settings.rag_ingest_batch_size,
            concurrency=settings.rag_ingest_concurrency,
        )
        if job is None:
            _raise_import_in_progress(store, library.collection)
        # Register immediately so the frontend can subscribe while indexing.
        try:
            registry.save(library)
        except (OSError, RAGLibraryError):
            job.finish("failed", error={"code": "library_save_failed", "message": "语料库登记失败，请重试"})
            store.save(job)
            raise
        _spawn_import_job(
            job,
            entries=entries,
            svc=svc,
            store=store,
            library=library,
            registry=registry,
        )
        summary = RAGLibrarySummary(
            **library.__dict__, points_count=0, status="indexing", compatible=True
        )
        body = RAGLibraryUploadResponse(
            library=summary,
            total=len(entries),
            indexed=0,
            message=f"已提交入库任务，filename={filename}",
            job_id=job.job_id,
            status=job.status,
        )
        logger.info(
            "RAG 语料库异步入库已提交: job=%s collection=%s total=%d",
            job.job_id,
            library.collection,
            len(entries),
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=body.model_dump())

    try:
        indexed = await svc.index(
            entries,
            collection=library.collection,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
        )
        registry.save(library)
        collection = next((item for item in await svc.list_collections() if item["name"] == library.collection), {})
    except RAGLibraryError as exc:
        raise HTTPException(status_code=400, detail={"code": "rag_library_invalid", "message": str(exc)}) from exc
    except TranslationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    summary = RAGLibrarySummary(
        **library.__dict__, points_count=collection.get("points_count", indexed),
        status=collection.get("status", "green"), compatible=collection.get("compatible", True),
    )
    return RAGLibraryUploadResponse(library=summary, total=len(entries), indexed=indexed, message=f"语料入库成功，filename={filename}")


@router.post(
    "/corpus/upload",
    response_model=CorpusUploadResponse,
    summary="上传 RAG 双语语料",
)
async def upload_corpus(
    file: UploadFile = File(..., description="双语语料文件 .xlsx/.xls/.csv/.json/.tmx"),
    collection: str | None = Form(None, description="目标 Qdrant collection 名，不填则用默认值；不存在时自动创建"),
    project_id: str | None = Form(None, description="项目 ID；提供后使用项目绑定的 collection"),
    source_lang: str | None = Form(None, description="源语言代码"),
    target_lang: str | None = Form(None, description="目标语言代码"),
    mode: Literal["sync", "async", "auto"] = Form(
        "auto",
        description="入库方式：sync 同步等待、async 立即返回 job_id、auto 按行数阈值决定",
    ),
    svc: RAGService = Depends(get_rag_service),
    projects: ProjectResourceManager = Depends(get_project_resource_manager),
    settings: Settings = Depends(get_settings),
) -> CorpusUploadResponse:
    filename = file.filename or "uploaded"
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in _ALLOWED_SUFFIX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的语料格式: {suffix or '<无扩展名>'}（仅支持 .xlsx/.xls/.csv/.json/.tmx）",
        )

    if project_id:
        if collection is not None:
            raise HTTPException(status_code=400, detail="project_id 与 collection 不可同时提供")
        try:
            profile = projects.profile(project_id)
            collection = profile.qdrant_collection
            resolved_source_lang, resolved_target_lang = resolve_project_language_pair(
                project_source_lang=profile.source_lang,
                project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs,
                source_lang=source_lang,
                target_lang=target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
        except ProjectProfileError as exc:
            raise HTTPException(status_code=404, detail="项目不存在") from exc
        if not collection:
            raise HTTPException(status_code=400, detail="项目未绑定 Qdrant collection")
    else:
        try:
            resolved_source_lang, resolved_target_lang = resolve_optional_language_pair(
                source_lang,
                target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=400, detail=exc.to_detail()) from exc

    # Match the standalone translation defaults for old unscoped clients.
    if resolved_source_lang is None and resolved_target_lang is None:
        resolved_source_lang, resolved_target_lang = "zh", "en"

    try:
        content = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.upload_max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"code": "upload_too_large", "message": f"文件不得超过 {settings.upload_max_bytes / 1_000_000:g} MB"},
        )

    try:
        parsed = parse_corpus_bytes(
            content,
            filename,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
        )
    except CorpusParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not parsed:
        raise HTTPException(status_code=400, detail="语料为空或全部行无效")
    if len(parsed) > settings.upload_max_rows:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"code": "upload_too_many_rows", "message": "RAG 条目超过安全上限"},
        )

    entries = [CorpusEntry(**row) for row in parsed]
    store = get_import_job_store()
    target_collection = collection or svc.collection
    if _resolve_import_mode(mode, total=len(entries), settings=settings) == "async":
        job = store.create_if_idle(
            collection=target_collection,
            project_id=project_id,
            filename=filename,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
            total=len(entries),
            batch_size=settings.rag_ingest_batch_size,
            concurrency=settings.rag_ingest_concurrency,
        )
        if job is None:
            _raise_import_in_progress(store, target_collection)
        _spawn_import_job(job, entries=entries, svc=svc, store=store)
        logger.info(
            "RAG 语料异步入库已提交: job=%s collection=%s total=%d",
            job.job_id,
            target_collection,
            len(entries),
        )
        body = CorpusUploadResponse(
            collection=target_collection,
            total=len(entries),
            indexed=0,
            message=f"已提交入库任务，filename={filename}",
            job_id=job.job_id,
            status=job.status,
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=body.model_dump())

    try:
        indexed = await svc.index(
            entries,
            collection=collection,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
        )
    except TranslationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    logger.info(
        "RAG 语料上传完成: filename=%s parsed=%d indexed=%d",
        filename,
        len(parsed),
        indexed,
    )
    return CorpusUploadResponse(
        collection=target_collection,
        total=len(parsed),
        indexed=indexed,
        message=f"语料入库成功，filename={filename}",
    )


@router.get(
    "/imports/{job_id}",
    response_model=ImportJobResponse,
    summary="查询语料入库任务进度",
)
async def get_import_job(job_id: str) -> ImportJobResponse:
    job = get_import_job_store().get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "import_job_not_found", "message": "入库任务不存在或已过期"},
        )
    return ImportJobResponse(**job.to_dict())


@router.get(
    "/imports",
    response_model=ImportJobListResponse,
    summary="列出语料入库任务",
)
async def list_import_jobs(
    project_id: str | None = Query(None, description="按项目过滤"),
    status_filter: Literal[
        "queued", "running", "succeeded", "failed", "canceled", "interrupted"
    ]
    | None = Query(None, alias="status", description="按状态过滤"),
    limit: int = Query(20, ge=1, le=100),
) -> ImportJobListResponse:
    jobs = get_import_job_store().list(
        project_id=project_id,
        statuses=[status_filter] if status_filter else None,
        limit=limit,
    )
    return ImportJobListResponse(
        items=[ImportJobResponse(**job.to_dict()) for job in jobs],
        total=len(jobs),
    )


@router.get(
    "/collections",
    response_model=CollectionListResponse,
    summary="列出 Qdrant collections",
)
async def list_collections(
    svc: RAGService = Depends(get_rag_service),
    projects: ProjectResourceManager = Depends(get_project_resource_manager),
) -> CollectionListResponse:
    bindings: dict[str, list[str]] = {}
    for project_id, profile in projects.registry.list():
        if profile.qdrant_collection:
            bindings.setdefault(profile.qdrant_collection, []).append(project_id)
    try:
        items = await svc.list_collections()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"code": "qdrant_unavailable", "message": "无法读取 Qdrant collections"},
        ) from exc
    return CollectionListResponse(
        items=[
            CollectionSummary(
                **item,
                bound_project_ids=sorted(bindings.get(item["name"], [])),
            )
            for item in items
        ]
    )


@router.post(
    "/search",
    response_model=RAGSearchResponse,
    summary="手动测试 RAG 检索",
)
async def search(
    req: RAGSearchRequest,
    svc: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
    projects: ProjectResourceManager = Depends(get_project_resource_manager),
) -> RAGSearchResponse:
    collection = req.collection
    library = None
    # 非 None = 这次是「项目勾了多个库」的检索，走 search_collections 合并结果；
    # None = 单库路径（global/special/旧版 collection），仍用 collection。
    project_collections: list[str] | None = None
    resolved_source_lang = req.source_lang
    resolved_target_lang = req.target_lang
    if req.scope == "global":
        try:
            library = get_rag_library_registry().resolve("global")
            collection = library.collection
        except RAGLibraryError:
            collection = (settings.rag_global_collection or "").strip()
        if not collection:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "rag_scope_not_configured",
                    "message": "global RAG 作用域未配置",
                },
            )
    elif req.scope == "special":
        try:
            library = get_rag_library_registry().resolve("special", req.library_id)
            collection = library.collection
        except RAGLibraryError:
            collection = (settings.rag_special_collection or "").strip() if not req.library_id else ""
        if not collection:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "code": "rag_scope_not_configured",
                    "message": "special RAG 作用域未配置",
                },
            )
    elif req.scope == "project":
        try:
            profile = projects.profile(req.project_id)
        except ProjectProfileError as exc:
            is_not_found = "not found" in str(exc).lower()
            raise HTTPException(
                status_code=(status.HTTP_404_NOT_FOUND if is_not_found else status.HTTP_400_BAD_REQUEST),
                detail={
                    "code": "rag_project_not_found" if is_not_found else "rag_project_invalid",
                    "message": "RAG 项目不存在" if is_not_found else "RAG 项目配置无效",
                },
            ) from exc
        # 一个项目可以勾多个共享语料库；resolve_collections 按 None/[] 的不同语义
        # 算出这次到底查哪些 collection（停用的库自动跳过）。
        project_collections = resolve_collections(
            profile.rag_library_ids,
            profile.qdrant_collection,
        )
        # 只有「从没设置过（None）且项目自己也没有 collection」才是真的没得查。
        # 显式清空勾选（[]）是合法语义——用户就是不要 RAG 参考，让它按空结果返回，
        # 不该当成配置错误；勾了的库全被停用时同理。
        if not project_collections and profile.rag_library_ids is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "code": "rag_project_invalid",
                    "message": "RAG 项目未配置 collection",
                },
            )
        try:
            resolved_source_lang, resolved_target_lang = resolve_project_language_pair(
                project_source_lang=profile.source_lang,
                project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs,
                source_lang=req.source_lang,
                target_lang=req.target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=409, detail=exc.to_detail()) from exc

    if req.scope != "project":
        try:
            resolved_source_lang, resolved_target_lang = resolve_optional_language_pair(
                req.source_lang,
                req.target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=400, detail=exc.to_detail()) from exc

    try:
        if project_collections is not None:
            # 多库检索：逐库并发查再按分数合并取 Top-K，空列表直接得空结果。
            results = await svc.search_collections(
                req.query,
                project_collections,
                threshold=req.threshold,
                top_k=req.top_k,
                source_lang=resolved_source_lang,
                target_lang=resolved_target_lang,
            )
        else:
            results = await svc.search(
                req.query,
                threshold=req.threshold,
                top_k=req.top_k,
                collection=collection,
                source_lang=resolved_source_lang,
                target_lang=resolved_target_lang,
            )
    except TranslationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={"code": "rag_upstream_error", "message": "RAG 检索失败"},
        ) from exc
    return RAGSearchResponse(
        query=req.query,
        scope=req.scope,
        project_id=req.project_id,
        library_id=library.id if library and req.scope == "special" else None,
        library_name=library.name if library else None,
        source_lang=resolved_source_lang,
        target_lang=resolved_target_lang,
        total=len(results),
        results=results,
    )
