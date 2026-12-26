from __future__ import annotations

import uuid
from contextlib import ExitStack
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.dependencies import check_collection_binding
from app.schemas.projects import (
    ProjectCreateRequest,
    ProjectDeleteResponse,
    ProjectLanguagePreferencesResponse,
    ProjectLanguagePreferencesUpdate,
    ProjectLanguagePromptResponse,
    ProjectListResponse,
    ProjectPunctuationConversionsResponse,
    ProjectPunctuationConversionsUpdate,
    ProjectRagLibrariesResponse,
    ProjectRagLibrariesUpdate,
    ProjectSummary,
    ProjectTagRulesResponse,
    ProjectTagRulesUpdate,
)
from app.services.import_jobs import get_import_job_store
from app.services.language_prompts import language_prompt_section
from app.services.languages import normalize_language_code
from app.services.project_service import (
    ProjectNameConflict,
    ProjectProfile,
    ProjectProfileError,
    ProjectResourceManager,
    collection_in_use_by_others,
    get_project_resource_manager,
    project_files_in_use,
)
from app.services.rag_library_service import RAGLibraryError, get_rag_library_registry
from app.services.rag_service import RAGService, get_rag_service

router = APIRouter(prefix="/projects", tags=["projects"])


def _project_summary(
    resources: ProjectResourceManager,
    project_id: str,
    profile: ProjectProfile,
    collections: dict[str, dict],
) -> ProjectSummary:
    collection = collections.get(profile.qdrant_collection or "")
    try:
        glossary_total = len(resources.terminology(project_id).candidates)
    except ProjectProfileError:
        glossary_total = 0
    return ProjectSummary(
        id=project_id,
        name=profile.name,
        source_lang=profile.source_lang,
        target_lang=profile.target_lang,
        target_langs=list(profile.target_langs),
        language_pair=profile.language_pair,
        qdrant_collection=profile.qdrant_collection,
        collection_managed=profile.collection_managed,
        tag_rules=list(profile.tag_rules),
        punctuation_conversions=list(getattr(profile, "punctuation_conversions", ())),
        glossary_total=glossary_total,
        collection_exists=collection is not None,
        collection_points=int((collection or {}).get("points_count", 0)),
        collection_compatible=bool((collection or {}).get("compatible", False)),
        allow_web_search=profile.allow_web_search,
        language_preferences=profile.language_preferences or {},
        # 原样透出 None/[]：前端要靠这个区分「没设置过」和「一个都不勾」。
        rag_library_ids=(
            list(profile.rag_library_ids)
            if profile.rag_library_ids is not None
            else None
        ),
    )


@router.get("", response_model=ProjectListResponse)
async def list_projects(
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ProjectListResponse:
    collections = {item["name"]: item for item in await rag.list_collections()}
    return ProjectListResponse(items=[
        _project_summary(resources, pid, profile, collections)
        for pid, profile in resources.registry.list()
    ])


@router.post("", response_model=ProjectSummary, status_code=status.HTTP_201_CREATED)
async def create_project(
    payload: ProjectCreateRequest,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ProjectSummary:
    collection = payload.qdrant_collection or f"langlobal_{uuid.uuid4().hex[:12]}"
    existing = {item["name"]: item for item in await rag.list_collections()}
    if collection in existing and not existing[collection]["compatible"]:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "rag_collection_incompatible",
                "message": "所选 collection 不是兼容的 Langlobal hybrid schema",
            },
        )
    try:
        with get_import_job_store().try_claim(collection, shared=True) as available:
            if not available:
                raise HTTPException(409, detail={"code": "rag_collection_busy", "message": "语料库正在变更，请稍后再试"})
            check_collection_binding(get_rag_library_registry(), collection)
            project_id, profile = resources.registry.create(
                name=payload.name,
                source_lang=payload.source_lang,
                target_lang=payload.target_lang,
                target_langs=payload.target_langs,
                language_preferences=payload.language_preferences,
                qdrant_collection=collection,
                collection_managed=payload.qdrant_collection is None,
            )
    except ProjectNameConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "project_name_conflict", "message": str(exc)},
        ) from exc
    except ProjectProfileError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "project_conflict", "message": str(exc)},
        ) from exc
    return _project_summary(resources, project_id, profile, existing)


@router.delete("/{project_id:path}", response_model=ProjectDeleteResponse)
async def delete_project(
    project_id: str,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> ProjectDeleteResponse:
    try:
        profile = resources.profile(project_id)
    except ProjectProfileError as exc:
        if "not found" in str(exc).lower():
            return ProjectDeleteResponse(project_id=project_id, project_deleted=False)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # File-managed MVP profiles can contain independent reference assets.
    if not profile.api_managed:
        raise HTTPException(409, detail={"code": "file_managed_project", "message": "请通过档案目录管理此项目"})

    profiles = resources.registry.list()
    if project_files_in_use(profile, profiles):
        raise HTTPException(409, detail={"code": "project_assets_in_use", "message": "其他项目仍在使用此项目的文件"})
    owner = next((pid for pid, candidate in profiles if candidate.profile_dir == profile.profile_dir), project_id)
    store = get_import_job_store()
    with ExitStack() as locks:
        if not locks.enter_context(store.try_claim(owner, namespace="project-resources")):
            raise HTTPException(409, detail={"code": "project_importing", "message": "项目资源正在更新，请稍后再试"})
        libraries = get_rag_library_registry()
        registered = {library.collection: library for library in libraries.list()}
        owned = {name: lib for name, lib in registered.items() if lib.owner_project_id == owner}
        for lib in owned.values():
            if not locks.enter_context(store.try_claim(lib.id, namespace="library-links")):
                raise HTTPException(409, detail={"code": "project_assets_in_use", "message": "语料库订阅正在变更"})
        # An unowned registered library is a separate, shared resource.
        collections = set(owned)
        default = profile.qdrant_collection
        if (default and profile.collection_managed and default not in registered
                and not collection_in_use_by_others(profiles, owner, default)):
            collections.add(default)

        collection_deleted = False
        # Reserve every target before deleting the first one. Keep imports out until
        # the profile is gone, including when its default collection was never registered.
        for name in sorted(collections):
            if not locks.enter_context(store.try_claim(name)) or store.active_for_collection(name) is not None:
                raise HTTPException(409, detail={"code": "project_importing", "message": "项目语料库正在导入，请等待完成后再删除项目"})
        if collections:
            # A peer might have bound a default or subscribed just before we acquired the leases.
            current = resources.registry.list()
            if any(collection_in_use_by_others(
                current, owner, name, owned[name].id if name in owned else None
            ) for name in collections):
                raise HTTPException(409, detail={"code": "project_assets_in_use", "message": "其他项目仍在使用此项目的语料库"})
        for name in sorted(collections):
            try:
                removed = await rag.delete_collection(name)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail={"code": "qdrant_delete_failed", "message": "项目语料库删除失败，项目未删除"},
                ) from exc
            collection_deleted = collection_deleted or removed
            if name in owned:
                try:
                    libraries.delete(owned[name].id)
                except (OSError, RAGLibraryError) as exc:
                    raise HTTPException(500, detail={"code": "library_delete_failed", "message": "语料库登记删除失败，请重试"}) from exc
        try:
            deleted = resources.registry.delete(owner)
        except ProjectProfileError as exc:
            raise HTTPException(409, detail={"code": "project_conflict", "message": str(exc)}) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail="项目资源删除失败") from exc
    if deleted is not None:
        resources.evict(deleted)
    return ProjectDeleteResponse(
        project_id=project_id,
        project_deleted=deleted is not None,
        collection=profile.qdrant_collection,
        collection_deleted=collection_deleted,
    )


@router.get("/{project_id:path}/tag-rules", response_model=ProjectTagRulesResponse)
async def get_project_tag_rules(
    project_id: str,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectTagRulesResponse:
    try:
        profile = resources.profile(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ProjectTagRulesResponse(
        project_id=project_id,
        tag_rules=list(profile.tag_rules),
        punctuation_conversions=list(getattr(profile, "punctuation_conversions", ())),
    )


@router.get(
    "/{project_id:path}/punctuation-conversions",
    response_model=ProjectPunctuationConversionsResponse,
)
async def get_project_punctuation_conversions(
    project_id: str,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectPunctuationConversionsResponse:
    try:
        profile = resources.profile(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ProjectPunctuationConversionsResponse(
        project_id=project_id,
        punctuation_conversions=list(getattr(profile, "punctuation_conversions", ())),
    )


@router.patch(
    "/{project_id:path}/language-preferences",
    response_model=ProjectLanguagePreferencesResponse,
)
async def update_project_language_preferences(
    project_id: str,
    payload: ProjectLanguagePreferencesUpdate,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectLanguagePreferencesResponse:
    try:
        profile = resources.registry.update_language_preferences(
            project_id,
            payload.language_preferences,
        )
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProjectLanguagePreferencesResponse(
        project_id=project_id,
        language_preferences=profile.language_preferences or {},
    )


@router.get(
    "/{project_id:path}/language-prompt",
    response_model=ProjectLanguagePromptResponse,
)
async def get_project_language_prompt(
    project_id: str,
    target_lang: str,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectLanguagePromptResponse:
    try:
        profile = resources.profile(project_id)
        normalized_target = normalize_language_code(
            target_lang,
            field_name="target_lang",
        )
        if normalized_target not in profile.target_langs:
            raise ProjectProfileError("target_lang 未包含在项目 target_langs 中")
    except (ProjectProfileError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProjectLanguagePromptResponse(
        project_id=project_id,
        target_lang=normalized_target,
        prompt=language_prompt_section(
            normalized_target,
            profile.language_preferences,
        ),
    )


@router.patch("/{project_id:path}/tag-rules", response_model=ProjectTagRulesResponse)
async def update_project_tag_rules(
    project_id: str,
    payload: ProjectTagRulesUpdate,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectTagRulesResponse:
    try:
        profile = resources.registry.update_tag_rules(project_id, payload.tag_rules)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProjectTagRulesResponse(
        project_id=project_id,
        tag_rules=list(profile.tag_rules),
        punctuation_conversions=list(getattr(profile, "punctuation_conversions", ())),
    )


@router.patch(
    "/{project_id:path}/punctuation-conversions",
    response_model=ProjectPunctuationConversionsResponse,
)
async def update_project_punctuation_conversions(
    project_id: str,
    payload: ProjectPunctuationConversionsUpdate,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectPunctuationConversionsResponse:
    try:
        profile = resources.registry.update_punctuation_conversions(
            project_id,
            payload.punctuation_conversions,
        )
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ProjectPunctuationConversionsResponse(
        project_id=project_id,
        punctuation_conversions=list(profile.punctuation_conversions),
    )


@router.patch(
    "/{project_id:path}/rag-libraries",
    response_model=ProjectRagLibrariesResponse,
)
async def update_project_rag_libraries(
    project_id: str,
    payload: ProjectRagLibrariesUpdate,
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> ProjectRagLibrariesResponse:
    try:
        resources.profile(project_id)
    except ProjectProfileError as exc:
        # 先判项目存在：项目本身就不存在时还去报「未知库 id」会把排查方向带偏。
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # 去重保序后再校验，未知 id 的报错里就不会重复列同一个 id。
    requested = list(dict.fromkeys(item.strip() for item in payload.library_ids))

    def check_registered() -> None:
        try:
            known = {library.id for library in get_rag_library_registry().list()}
        except RAGLibraryError as exc:
            raise HTTPException(
                status_code=500,
                detail={"code": "rag_library_registry_invalid", "message": str(exc)},
            ) from exc
        unknown = [item for item in requested if item not in known]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail={
                    "code": "unknown_rag_libraries",
                    "message": f"未知的语料库 id: {', '.join(unknown)}",
                },
            )

    check_registered()
    store = get_import_job_store()
    with ExitStack() as locks:
        for library_id in requested:
            if not locks.enter_context(store.try_claim(library_id, namespace="library-links", shared=True)):
                raise HTTPException(409, detail={"code": "library_busy", "message": "语料库正在删除，请刷新后重试"})
        # Recheck after acquiring the leases in case a deletion just completed.
        if requested:
            check_registered()
        try:
            profile = resources.registry.update_rag_library_ids(project_id, requested)
        except ProjectProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        # profile 刚被覆盖写入，这里一定是 list；空数组原样回显，绝不折算成 null。
        return ProjectRagLibrariesResponse(
            project_id=project_id,
            library_ids=list(profile.rag_library_ids or []),
        )
