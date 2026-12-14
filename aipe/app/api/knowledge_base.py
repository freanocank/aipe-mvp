from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.knowledge_documents import router as document_router
from app.config import Settings, get_settings
from app.errors import TranslationError
from app.schemas.knowledge_base import (
    KnowledgeBaseListResponse,
    KnowledgeBaseSummary,
    KnowledgeBaseUploadResponse,
    KnowledgeFileSummary,
    KnowledgeFileUpdateRequest,
    KnowledgeSearchFailure,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeSourceResult,
)
from app.services.knowledge_base_service import (
    KnowledgeBase,
    KnowledgeBaseError,
    chunks_to_corpus_entries,
    get_knowledge_base_registry,
    normalize_kb_type,
    scope_to_kb_type,
)
from app.services.knowledge_relevance import select_localization_references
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
from app.services.rag_service import RAGService, get_rag_service
from app.utils.knowledge_parser import KnowledgeParseError, parse_and_chunk_knowledge

router = APIRouter(prefix="/kb", tags=["knowledge-base"])
router.include_router(document_router)


async def _collection_state(svc: RAGService) -> dict[str, dict]:
    try:
        return {item["name"]: item for item in await svc.list_collections()}
    except Exception:  # noqa: BLE001 - 列表接口在 Qdrant 不可用时仍返回持久化文件元数据
        return {}


def _file_summary(item) -> KnowledgeFileSummary:
    return KnowledgeFileSummary(**item.__dict__, display_name=item.display_name)


def _summary(kb: KnowledgeBase, collections: dict[str, dict]) -> KnowledgeBaseSummary:
    collection = collections.get(kb.collection, {})
    return KnowledgeBaseSummary(
        kb_id=kb.id,
        type=kb.kb_type,
        name=kb.name,
        collection=kb.collection,
        files=[_file_summary(item) for item in kb.files],
        chunks=kb.chunks,
        points_count=collection.get("points_count", 0),
        status=collection.get("status", "missing"),
        compatible=collection.get("compatible", False),
    )


def _locate_file(registry, file_id: str):
    """在两类知识库里按 id 找到文件，返回 ``(kb, file)``。"""

    for kb in registry.list():
        for item in kb.files:
            if item.id == file_id:
                return kb, item
    return None, None


@router.get(
    "/list", response_model=KnowledgeBaseListResponse, summary="列出游戏/本地化知识库"
)
async def list_knowledge_bases(
    svc: RAGService = Depends(get_rag_service),
) -> KnowledgeBaseListResponse:
    registry = get_knowledge_base_registry()
    try:
        bases = registry.list()
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=500,
            detail={"code": "kb_registry_invalid", "message": str(exc)},
        ) from exc
    collections = await _collection_state(svc)
    return KnowledgeBaseListResponse(kbs=[_summary(kb, collections) for kb in bases])


@router.post(
    "/upload",
    response_model=KnowledgeBaseUploadResponse,
    summary="上传、分块并写入游戏/本地化知识库",
)
async def upload_knowledge_base(
    kb_type: str | None = Form(default=None, description="game 或 l10n"),
    type_: str | None = Form(
        default=None, alias="type", description="kb_type 的兼容别名"
    ),
    source_lang: str | None = Form(default=None),
    target_lang: str | None = Form(default=None),
    file: UploadFile = File(...),
    svc: RAGService = Depends(get_rag_service),
    settings: Settings = Depends(get_settings),
) -> KnowledgeBaseUploadResponse:
    if kb_type and type_ and kb_type.strip().lower() != type_.strip().lower():
        raise HTTPException(status_code=400, detail="kb_type 与 type 不可冲突")
    try:
        resolved_type = normalize_kb_type(kb_type or type_ or "")
        resolved_source, resolved_target = resolve_optional_language_pair(
            source_lang,
            target_lang,
        )
    except KnowledgeBaseError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "kb_type_invalid", "message": str(exc)},
        ) from exc
    except LanguageContractError as exc:
        raise HTTPException(status_code=400, detail=exc.to_detail()) from exc

    filename = Path(file.filename or "knowledge.md").name
    try:
        raw = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(raw) > settings.upload_max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"code": "upload_too_large", "message": f"文件不得超过 {settings.upload_max_bytes / 1_000_000:g} MB"},
        )
    try:
        chunks = parse_and_chunk_knowledge(
            raw,
            filename,
            chunk_size=settings.kb_chunk_size,
            chunk_overlap=settings.kb_chunk_overlap,
            max_extracted_chars=settings.kb_max_extracted_chars,
            max_chunks=settings.kb_max_chunks,
        )
    except (KnowledgeParseError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "kb_parse_failed", "message": str(exc)},
        ) from exc

    registry = get_knowledge_base_registry()
    async with registry.operation_lock:
        kb = registry.get(resolved_type)
        prepared_record = registry.prepare_file(
            kb_type=resolved_type,
            filename=filename,
            content_type=file.content_type or "application/octet-stream",
            raw=raw,
            chunks=len(chunks),
            source_lang=resolved_source,
            target_lang=resolved_target,
        )
        record = registry.available_upload_record(prepared_record)
        entries = chunks_to_corpus_entries(chunks, file=record)
        try:
            indexed = await svc.index(entries, collection=kb.collection, wait=True)
            registry.save_source(record, raw)
            deduplicated = registry.save_file(record)
        except KnowledgeBaseError as exc:
            raise HTTPException(
                status_code=500,
                detail={"code": "kb_registry_invalid", "message": str(exc)},
            ) from exc
        except TranslationError as exc:
            raise HTTPException(
                status_code=502,
                detail={"code": "kb_index_failed", "message": "知识库入库失败"},
            ) from exc

        refreshed = registry.get(resolved_type)
        collections = await _collection_state(svc)
        return KnowledgeBaseUploadResponse(
            kb=_summary(refreshed, collections),
            file=KnowledgeFileSummary(**record.__dict__),
            total_chunks=len(chunks),
            indexed=indexed,
            deduplicated=deduplicated,
            message="知识库文件已分块并入库",
        )


@router.patch(
    "/files/{file_id}",
    response_model=KnowledgeBaseListResponse,
    summary="重命名（别名）或停用某个知识库文件",
)
async def update_knowledge_file(
    file_id: str,
    request: KnowledgeFileUpdateRequest,
    svc: RAGService = Depends(get_rag_service),
) -> KnowledgeBaseListResponse:
    registry = get_knowledge_base_registry()
    async with registry.operation_lock:
        try:
            kb, item = _locate_file(registry, file_id)
            if kb is None or item is None:
                raise KnowledgeBaseError(f"知识库文件不存在: {file_id}")
            if request.disabled is not None:
                await svc.set_knowledge_file_disabled(
                    kb.collection, file_id=file_id, disabled=request.disabled
                )
            registry.update_file(file_id, alias=request.alias, disabled=request.disabled)
            bases = registry.list()
        except KnowledgeBaseError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "kb_file_not_found", "message": str(exc)},
            ) from exc
        collections = await _collection_state(svc)
        return KnowledgeBaseListResponse(kbs=[_summary(kb, collections) for kb in bases])


@router.delete(
    "/files/{file_id}",
    response_model=KnowledgeBaseListResponse,
    summary="删除某个知识库文件及其向量",
)
async def delete_knowledge_file(
    file_id: str,
    svc: RAGService = Depends(get_rag_service),
) -> KnowledgeBaseListResponse:
    registry = get_knowledge_base_registry()
    async with registry.operation_lock:
        try:
            kb, item = _locate_file(registry, file_id)
            if kb is None or item is None:
                raise KnowledgeBaseError(f"知识库文件不存在: {file_id}")
            await svc.delete_knowledge_file_points(kb.collection, file_id=file_id)
            registry.remove_file(file_id)
            bases = registry.list()
        except KnowledgeBaseError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "kb_file_not_found", "message": str(exc)},
            ) from exc
        except TranslationError as exc:
            raise HTTPException(
                status_code=502,
                detail={"code": "kb_delete_failed", "message": "知识库文件删除失败"},
            ) from exc
        collections = await _collection_state(svc)
        return KnowledgeBaseListResponse(kbs=[_summary(kb, collections) for kb in bases])


@router.post(
    "/search",
    response_model=KnowledgeSearchResponse,
    summary="同时检索项目 RAG、游戏知识库和本地化知识库",
)
async def search_knowledge_bases(
    request: KnowledgeSearchRequest,
    svc: RAGService = Depends(get_rag_service),
    projects: ProjectResourceManager = Depends(get_project_resource_manager),
) -> KnowledgeSearchResponse:
    registry = get_knowledge_base_registry()
    resolved_source = request.source_lang
    resolved_target = request.target_lang
    collections: dict[str, str] = {}

    if "project_rag" in request.kb_scopes:
        try:
            profile = projects.profile(request.project_id)
            resolved_source, resolved_target = resolve_project_language_pair(
                project_source_lang=profile.source_lang,
                project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs,
                source_lang=request.source_lang,
                target_lang=request.target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
        except ProjectProfileError as exc:
            raise HTTPException(
                status_code=404,
                detail={"code": "rag_project_not_found", "message": "RAG 项目不存在"},
            ) from exc
        if not profile.qdrant_collection:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "rag_project_invalid",
                    "message": "RAG 项目未配置 collection",
                },
            )
        collections["project_rag"] = profile.qdrant_collection
    else:
        try:
            resolved_source, resolved_target = resolve_optional_language_pair(
                request.source_lang,
                request.target_lang,
            )
        except LanguageContractError as exc:
            raise HTTPException(status_code=400, detail=exc.to_detail()) from exc

    empty_scopes: set[str] = set()
    for scope in request.kb_scopes:
        if scope == "project_rag":
            continue
        kb = registry.get(scope_to_kb_type(scope))
        collections[scope] = kb.collection
        if kb.chunks == 0:
            empty_scopes.add(scope)

    async def retrieve(scope: str) -> tuple[str, list | Exception]:
        if scope in empty_scopes:
            return scope, []
        try:
            language_filters = (
                {
                    "source_lang": resolved_source,
                    "target_lang": resolved_target,
                }
                if scope == "project_rag"
                else {}
            )
            query = request.query
            if scope != "project_rag" and request.question and request.question != query:
                query = (request.question + "\n" + query)[:10000]
            results = await svc.search(
                query,
                threshold=request.threshold,
                top_k=min(request.top_k * 4, 30) if scope == "l10n_kb" else request.top_k,
                collection=collections[scope],
                # 知识库文件可以被停用；停用后仍保留记录，但不再被检索命中。
                exclude_disabled=scope != "project_rag",
                **language_filters,
            )
            if scope == "l10n_kb":
                results = select_localization_references(
                    results,
                    question=request.question or request.query,
                    target_lang=resolved_target,
                    top_k=request.top_k,
                    min_similarity=max(0.45, request.threshold),
                )
            return scope, results
        except Exception as exc:  # noqa: BLE001 - 多源检索按来源隔离失败
            return scope, exc

    retrieved = await asyncio.gather(
        *(retrieve(scope) for scope in request.ordered_scopes)
    )
    results_by_scope = {}
    failures = {}
    sources = []
    for scope, outcome in retrieved:
        if isinstance(outcome, Exception):
            results = []
            failures[scope] = KnowledgeSearchFailure(
                code="rag_source_failed",
                message=f"{scope} 检索失败",
            )
        else:
            results = outcome
        results_by_scope[scope] = results
        sources.append(
            KnowledgeSourceResult(
                scope=scope,
                collection=collections[scope],
                total=len(results),
                results=results,
            )
        )

    return KnowledgeSearchResponse(
        query=request.query,
        kb_scopes=request.kb_scopes,
        kb_priorities=request.applied_priorities,
        project_id=request.project_id if "project_rag" in request.kb_scopes else None,
        source_lang=resolved_source,
        target_lang=resolved_target,
        total=sum(len(items) for items in results_by_scope.values()),
        results_by_scope=results_by_scope,
        sources=sources,
        failures=failures,
    )
