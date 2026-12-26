from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from typing import Annotated, Literal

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
from qdrant_client.http.exceptions import ApiException

from app.config import Settings, get_settings
from app.dependencies import check_collection_binding, check_upload_fields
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
    RAGLibraryConflict,
    RAGLibraryError,
    RAGLibraryNotFound,
    default_global_library,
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
) -> None:
    """后台执行入库并逐批推进 job 进度；任何异常都必须落到终态。"""
    job.status = "running"
    job.started_at = utc_now()
    job.touch()

    def _progress(done: int, total: int) -> None:
        job.done = min(done, total)
        job.touch()
        store.save(job)

    try:
        store.save(job)
        indexed = await svc.index(
            entries,
            collection=job.collection,
            source_lang=job.source_lang,
            target_lang=job.target_lang,
            progress_cb=_progress,
        )
        job.done = min(indexed, job.total)
        if indexed != job.total:
            job.finish("failed", error={"code": "incomplete_index", "message": f"入库数量不符 {indexed}/{job.total}"})
        else:
            job.finish("succeeded")
    except asyncio.CancelledError:
        job.finish(
            "canceled",
            error={"code": "import_canceled", "message": "入库任务已取消"},
        )
        raise
    except TranslationError:
        job.finish(
            "failed",
            error={"code": "embedding_failed", "message": "[ERROR: AI_FAIL] 向量生成或入库失败，请检查模型配置"},
        )
    except (ApiException, RuntimeError, ValueError, OSError, TypeError) as exc:
        logger.error("RAG 异步入库失败: job=%s type=%s", job.job_id, type(exc).__name__)
    finally:
        if job.status == "running":
            job.finish("failed", error={"code": "import_failed", "message": "入库失败，请检查服务状态后重试"})
        store.save(job)
        logger.info(
            "RAG 异步入库结束: job=%s status=%s done=%d/%d collection=%s",
            job.job_id,
            job.status,
            job.done,
            job.total,
            job.collection,
        )


def _spawn_import_job(
    job: ImportJob, *, entries: list[CorpusEntry], svc: RAGService, store: ImportJobStore,
) -> None:
    def collect(task: asyncio.Task) -> None:
        _background_imports.discard(task)
        # 调度后、协程第一次执行前取消时，协程自身的 finally 不会运行。
        if task.cancelled():
            if job.status == "queued":
                job.finish("canceled", error={"code": "import_canceled", "message": "入库任务已取消"})
                store.save(job)
        elif (exc := task.exception()) is not None:
            logger.error("入库任务异常结束: job=%s type=%s", job.job_id, type(exc).__name__)

    task = asyncio.create_task(_run_import_job(job, entries=entries, svc=svc, store=store))
    _background_imports.add(task)
    task.add_done_callback(collect)


async def stop_background_imports() -> None:
    """Finish per-job cancellation and release writers before provider clients close."""
    loop = asyncio.get_running_loop()
    tasks = [task for task in _background_imports if task.get_loop() is loop]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


@contextmanager
def _sync_import(store: ImportJobStore, collection: str) -> Iterator[None]:
    with store.try_claim(collection) as acquired:
        if not acquired or store.active_for_collection(collection) is not None:
            _raise_import_in_progress(store, collection)
        yield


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


async def _library_stats(svc: RAGService) -> dict[str, dict] | None:
    """A metrics failure after a completed mutation must not trigger a second upload."""
    try:
        return {item["name"]: item for item in await svc.list_collections()}
    except (ApiException, TranslationError, OSError, ValueError, RuntimeError) as exc:
        logger.warning("语料库统计暂不可用 type=%s", type(exc).__name__)
        return None


async def _library_list_response(svc: RAGService) -> RAGLibraryListResponse:
    """构建 RAG 库列表响应；改名/停用/删除后复用同一份投影逻辑。"""

    registry = get_rag_library_registry()
    collections = await _library_stats(svc)
    try:
        libraries = registry.list()
    except RAGLibraryError as exc:
        raise HTTPException(status_code=500, detail={"code": "rag_library_registry_invalid", "message": str(exc)}) from exc
    summaries = []
    for library in libraries:
        collection = (collections or {}).get(library.collection, {})
        summaries.append(RAGLibrarySummary(
            **library.__dict__, display_name=library.display_name,
            points_count=collection.get("points_count", 0),
            status=collection.get("status", "unknown" if collections is None else "missing"),
            compatible=collection.get("compatible", False),
        ))
    globals_ = sorted(
        (item for item in summaries if item.scope == "global"),
        key=lambda item: item.display_name.casefold(),
    )
    default = default_global_library(libraries)
    return RAGLibraryListResponse(
        global_library=next((item for item in globals_ if default and item.id == default.id), None),
        global_libraries=globals_,
        special_libraries=sorted((item for item in summaries if item.scope == "special"), key=lambda item: item.name.casefold()),
    )


@router.get("/libraries", response_model=RAGLibraryListResponse, summary="列出全局与专项 RAG 库")
async def list_libraries(
    svc: Annotated[RAGService, Depends(get_rag_service)],
) -> RAGLibraryListResponse:
    return await _library_list_response(svc)


@router.patch(
    "/libraries/{library_id}",
    response_model=RAGLibraryListResponse,
    summary="重命名（别名）或停用某个 RAG 库",
)
async def update_rag_library(
    library_id: str,
    request: RAGLibraryUpdateRequest,
    svc: Annotated[RAGService, Depends(get_rag_service)],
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
    except RAGLibraryNotFound as exc:
        raise HTTPException(404, detail={"code": "rag_library_not_found", "message": str(exc)}) from exc
    except RAGLibraryConflict as exc:
        raise HTTPException(409, detail={"code": "rag_library_conflict", "message": str(exc)}) from exc
    except RAGLibraryError as exc:
        raise HTTPException(500, detail={"code": "rag_library_registry_invalid", "message": str(exc)}) from exc
    return await _library_list_response(svc)


@router.delete(
    "/libraries/{library_id}",
    response_model=RAGLibraryListResponse,
    summary="删除语料库并清理项目订阅",
)
async def delete_rag_library(
    library_id: str,
    svc: Annotated[RAGService, Depends(get_rag_service)],
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> RAGLibraryListResponse:
    registry = get_rag_library_registry()
    library = next((item for item in registry.list() if item.id == library_id), None)
    if library is None:
        raise HTTPException(404, detail={"code": "rag_library_not_found", "message": "RAG 库不存在"})
    store = get_import_job_store()
    with (
        store.try_claim(library.id, namespace="library-links") as can_unlink,
        store.try_claim(library.collection) as acquired,
    ):
        if not can_unlink or not acquired or store.active_for_collection(library.collection) is not None:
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


@contextmanager
def _project_upload(
    store: ImportJobStore, projects: ProjectResourceManager | None, project_id: str | None,
    source_lang: str | None, target_lang: str | None,
) -> Iterator[tuple[str | None, str, str, str | None]]:
    """Resolve the binding under a project lease, including before a new library has an id."""
    if not project_id:
        try:
            src, dst = resolve_optional_language_pair(source_lang, target_lang)
        except LanguageContractError as exc:
            raise HTTPException(400, detail=exc.to_detail()) from exc
        yield None, src or "zh", dst or "en", None
        return

    resources = projects or get_project_resource_manager()
    try:
        owner = resources.registry.canonical_project_id(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(404, detail="项目不存在") from exc
    with store.try_claim(owner, namespace="project-resources", shared=True) as acquired:
        if not acquired:
            raise HTTPException(409, detail={"code": "project_busy", "message": "项目正在删除，请刷新后重试"})
        try:
            profile = resources.profile(owner)
            src, dst = resolve_project_language_pair(
                project_source_lang=profile.source_lang, project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs, source_lang=source_lang, target_lang=target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(409, detail=exc.to_detail()) from exc
        except ProjectProfileError as exc:
            raise HTTPException(404, detail="项目不存在") from exc
        yield owner, src, dst, profile.qdrant_collection


@router.post(
    "/libraries/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=RAGLibraryUploadResponse,
    summary="创建或追加全局/专项 RAG 库",
)
async def upload_library(
    scope: Annotated[Literal['global', 'special'], Form()],
    name: Annotated[str, Form(min_length=1, max_length=100)],
    file: Annotated[UploadFile, File()],
    svc: Annotated[RAGService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    project_id: str | None = Form(None),
    source_lang: str | None = Form(None, description="源语言代码"),
    target_lang: str | None = Form(None, description="目标语言代码"),
    mode: Literal["sync", "async", "auto"] = Form(
        "auto",
        description="入库方式：sync 同步等待、async 立即返回 job_id、auto 按行数阈值决定",
    ),
    projects: Annotated[ProjectResourceManager | None, Depends(get_project_resource_manager)] = None,
) -> RAGLibraryUploadResponse:
    store = get_import_job_store()
    with _project_upload(store, projects, project_id, source_lang, target_lang) as binding:
        project_id, resolved_source_lang, resolved_target_lang, _ = binding
        filename, entries = await _read_corpus_upload(
            file,
            settings,
            source_lang=resolved_source_lang,
            target_lang=resolved_target_lang,
        )
        key = f"{scope}:{project_id or ''}:{' '.join(name.split()).casefold()}"
        with store.try_claim(key, namespace="library-name") as claimed:
            if not claimed:
                raise HTTPException(409, detail={"code": "import_in_progress", "message": "同名语料库正在导入"})
            registry = get_rag_library_registry()
            try:
                library, _ = registry.prepare(scope, name, owner_project_id=project_id)
            except RAGLibraryError as exc:
                raise HTTPException(status_code=400, detail={"code": "rag_library_invalid", "message": str(exc)}) from exc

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
                    library = registry.save(library)
                except (OSError, RAGLibraryError):
                    job.finish("failed", error={"code": "library_save_failed", "message": "语料库登记失败，请重试"})
                    store.save(job)
                    raise
                _spawn_import_job(
                    job,
                    entries=entries,
                    svc=svc,
                    store=store,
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
                with _sync_import(store, library.collection):
                    indexed = await svc.index(
                        entries,
                        collection=library.collection,
                        source_lang=resolved_source_lang,
                        target_lang=resolved_target_lang,
                    )
                    if indexed != len(entries):
                        raise TranslationError(f"入库数量不符 {indexed}/{len(entries)}")
                    library = registry.save(library)
                    stats = await _library_stats(svc)
                    collection = (stats or {}).get(library.collection, {})
            except RAGLibraryError as exc:
                raise HTTPException(status_code=400, detail={"code": "rag_library_invalid", "message": str(exc)}) from exc
            except TranslationError as exc:
                raise HTTPException(status_code=500, detail="语料入库失败，请检查向量服务") from exc
            summary = RAGLibrarySummary(
                **library.__dict__, points_count=collection.get("points_count", indexed),
                status=collection.get("status", "unknown" if stats is None else "green"),
                compatible=collection.get("compatible", stats is not None),
            )
            return RAGLibraryUploadResponse(library=summary, total=len(entries), indexed=indexed, message=f"语料入库成功，filename={filename}")


@router.post(
    "/corpus/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=CorpusUploadResponse,
    summary="上传 RAG 双语语料",
)
async def upload_corpus(
    file: Annotated[UploadFile, File(description="双语语料文件 .xlsx/.xls/.csv/.json/.tmx")],
    svc: Annotated[RAGService, Depends(get_rag_service)],
    projects: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
    collection: str | None = Form(None, description="目标 Qdrant collection 名，不填则用默认值；不存在时自动创建"),
    project_id: str | None = Form(None, description="项目 ID；提供后使用项目绑定的 collection"),
    source_lang: str | None = Form(None, description="源语言代码"),
    target_lang: str | None = Form(None, description="目标语言代码"),
    mode: Literal["sync", "async", "auto"] = Form(
        "auto",
        description="入库方式：sync 同步等待、async 立即返回 job_id、auto 按行数阈值决定",
    ),
) -> CorpusUploadResponse:
    if project_id and collection is not None:
        raise HTTPException(status_code=400, detail="project_id 与 collection 不可同时提供")
    store = get_import_job_store()
    with _project_upload(store, projects, project_id, source_lang, target_lang) as binding:
        project_id, resolved_source_lang, resolved_target_lang, project_collection = binding
        if project_id:
            if not project_collection:
                raise HTTPException(status_code=400, detail="项目未绑定 Qdrant collection")
            collection = project_collection
        filename, entries = await _read_corpus_upload(
            file, settings, source_lang=resolved_source_lang, target_lang=resolved_target_lang,
        )
        target_collection = collection or svc.collection
        validate = partial(check_collection_binding, get_rag_library_registry())
        if _resolve_import_mode(mode, total=len(entries), settings=settings) == "async":
            job = store.create_if_idle(
                collection=target_collection,
                validate_collection=validate,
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
            with _sync_import(store, target_collection):
                validate(target_collection)
                indexed = await svc.index(
                    entries,
                    collection=collection,
                    source_lang=resolved_source_lang,
                    target_lang=resolved_target_lang,
                )
        except TranslationError as exc:
            raise HTTPException(status_code=500, detail="语料入库失败，请检查向量服务") from exc

        if indexed != len(entries):
            raise HTTPException(status_code=500, detail=f"入库数量不符 {indexed}/{len(entries)}")
        logger.info(
            "RAG 语料上传完成: filename=%s parsed=%d indexed=%d",
            filename,
            len(entries),
            indexed,
        )
        return CorpusUploadResponse(
            collection=target_collection,
            total=len(entries),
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
    svc: Annotated[RAGService, Depends(get_rag_service)],
    projects: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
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
    svc: Annotated[RAGService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
    projects: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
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
            registry=get_rag_library_registry(),
        )
        # 只有「从没设置过（None）且项目自己也没有 collection」才是真的没得查。
        # 显式清空勾选（[]）是合法语义——用户就是不要 RAG 参考，让它按空结果返回，
        # 不该当成配置错误；勾了的库全被停用时同理。
        if not project_collections and profile.rag_library_ids is None and not profile.qdrant_collection:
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

    top_k = req.top_k if "top_k" in req.model_fields_set else settings.rag_top_k
    if project_collections is None:
        chosen = collection or getattr(svc, "collection", None)
        if chosen and not resolve_collections(None, chosen, registry=get_rag_library_registry()):
            project_collections = []
    try:
        if project_collections == []:
            results = []
        elif project_collections is not None:
            # 多库检索：逐库并发查再按分数合并取 Top-K，空列表直接得空结果。
            results = await svc.search_collections(
                req.query,
                project_collections,
                threshold=req.threshold,
                top_k=top_k,
                source_lang=resolved_source_lang,
                target_lang=resolved_target_lang,
            )
        else:
            results = await svc.search(
                req.query,
                threshold=req.threshold,
                top_k=top_k,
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
