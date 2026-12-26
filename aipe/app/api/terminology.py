from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status

from app.config import Settings, get_settings
from app.dependencies import check_upload_fields
from app.errors import TerminologyError
from app.schemas.terminology import (
    MultilingualTerminologyResponse,
    TerminologyListResponse,
    TerminologyTablesResponse,
    TerminologyTableSummary,
    TerminologyUploadResponse,
)
from app.services.languages import (
    LanguageContractError,
    resolve_optional_language_pair,
    resolve_project_language_pair,
)
from app.services.project_service import (
    ProjectProfileError,
    ProjectResourceManager,
    TerminologyTableNotFound,
    get_project_resource_manager,
)
from app.services.terminology_service import (
    TerminologyService,
    get_terminology_service,
    term_key,
)
from app.utils.file_parser import (
    parse_multilingual_terminology_bytes,
    parse_terminology_bytes,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/terminology", tags=["terminology"])


_ALLOWED_SUFFIX = {".xlsx", ".xls", ".csv"}


def _resolve_languages(
    *,
    project_id: str | None,
    source_lang: str | None,
    target_lang: str | None,
    resources: ProjectResourceManager,
) -> tuple[str | None, str | None]:
    try:
        if project_id:
            profile = resources.profile(project_id)
            return resolve_project_language_pair(
                project_source_lang=profile.source_lang,
                project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs,
                source_lang=source_lang,
                target_lang=target_lang,
            )
        return resolve_optional_language_pair(source_lang, target_lang)
    except LanguageContractError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=TerminologyUploadResponse,
    summary="上传术语表",
)
async def upload_terminology(
    file: Annotated[UploadFile, File(description="术语表文件，.xlsx / .xls / .csv")],
    svc: Annotated[TerminologyService, Depends(get_terminology_service)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填使用旧全局术语表"),
    source_lang: str | None = Query(None, description="源语言代码"),
    target_lang: str | None = Query(None, description="目标语言代码"),
) -> TerminologyUploadResponse:
    resolved_source_lang, resolved_target_lang = _resolve_languages(
        project_id=project_id,
        source_lang=source_lang,
        target_lang=target_lang,
        resources=project_resources,
    )
    filename = file.filename or "uploaded"
    suffix = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if suffix not in _ALLOWED_SUFFIX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的术语表格式: {suffix or '<无扩展名>'}（仅支持 .xlsx/.xls/.csv）",
        )

    try:
        content = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.upload_max_bytes:
        raise HTTPException(status_code=413, detail=f"术语表不得超过 {settings.upload_max_bytes / 1_000_000:g} MB")

    try:
        parsed = parse_terminology_bytes(
            content, filename, source_lang=resolved_source_lang, target_lang=resolved_target_lang,
        )
    except TerminologyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not parsed:
        raise HTTPException(status_code=400, detail="术语表为空或全部行无效")
    if len(parsed) > settings.upload_max_rows:
        raise HTTPException(status_code=413, detail="术语条目超过安全上限")

    try:
        target_svc = (
            project_resources.terminology(
                project_id,
                target_lang=resolved_target_lang,
            )
            if project_id
            else svc.for_pair(resolved_source_lang, resolved_target_lang)
        )
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    previous_total = len(target_svc.candidates)
    previous_sources = {term_key(term.source) for term in target_svc.candidates}

    if project_id:
        target_svc = project_resources.replace_terminology(
            project_id,
            parsed,
            target_lang=resolved_target_lang,
        )
    else:
        target_svc.load(parsed)

    # Only the uploaded rows were written. Named/linked tables also appear in the project view.
    added = sum(term_key(row["source"]) not in previous_sources for row in parsed)
    updated = len(parsed) - added
    logger.info(
        "术语表上传完成: filename=%s project_id=%s parsed=%d total=%d added=%d updated=%d duplicates=%d",
        filename,
        project_id,
        len(parsed),
        len(target_svc.candidates),
        added,
        updated,
        target_svc.duplicate_count,
    )
    return TerminologyUploadResponse(
        total=len(target_svc.candidates),
        added=added,
        updated=updated,
        source_lang=resolved_source_lang,
        target_lang=resolved_target_lang,
        message=(
            f"术语表加载成功，previous_total={previous_total}, "
            f"repeated_sources={target_svc.duplicate_count}"
        ),
    )


@router.get(
    "",
    response_model=TerminologyListResponse,
    summary="查询当前术语表",
)
async def list_terminology(
    svc: Annotated[TerminologyService, Depends(get_terminology_service)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    limit: int = 100,
    offset: int = 0,
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填查询旧全局术语表"),
    source_lang: str | None = Query(None, description="源语言代码"),
    target_lang: str | None = Query(None, description="目标语言代码"),
) -> TerminologyListResponse:
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit 取值范围 [1, 1000]")
    if offset < 0:
        raise HTTPException(status_code=400, detail="offset 不能为负")
    resolved_source_lang, resolved_target_lang = _resolve_languages(
        project_id=project_id,
        source_lang=source_lang,
        target_lang=target_lang,
        resources=project_resources,
    )
    try:
        target_svc = (
            project_resources.terminology(
                project_id,
                target_lang=resolved_target_lang,
            )
            if project_id
            else svc.for_pair(resolved_source_lang, resolved_target_lang)
        )
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items = target_svc.candidates[offset : offset + limit]
    return TerminologyListResponse(
        total=len(target_svc.candidates),
        items=items,
        source_lang=resolved_source_lang,
        target_lang=resolved_target_lang,
    )


def _multilingual_response(
    entries: list[dict],
    target_langs: tuple[str, ...],
) -> MultilingualTerminologyResponse:
    counts = {
        code: sum(bool(item.get("translations", {}).get(code)) for item in entries)
        for code in target_langs
    }
    return MultilingualTerminologyResponse(
        total=len(entries),
        items=entries,
        counts_by_language=counts,
        missing_by_language={code: len(entries) - count for code, count in counts.items()},
    )


@router.get(
    "/multilingual",
    response_model=MultilingualTerminologyResponse,
    summary="查询项目多语言术语宽表",
)
async def list_multilingual_terminology(
    project_id: Annotated[str, Query(min_length=1)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> MultilingualTerminologyResponse:
    try:
        profile = project_resources.profile(project_id)
        entries = project_resources.multilingual_terminology(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _multilingual_response(entries, profile.target_langs)


@router.post(
    "/multilingual/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=MultilingualTerminologyResponse,
    summary="原子替换项目多语言术语宽表",
)
async def upload_multilingual_terminology(
    project_id: Annotated[str, Query(min_length=1)],
    file: Annotated[UploadFile, File()],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> MultilingualTerminologyResponse:
    try:
        profile = project_resources.profile(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = file.filename or "multilingual-glossary.csv"
    try:
        content = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.upload_max_bytes:
        raise HTTPException(status_code=413, detail=f"术语表不得超过 {settings.upload_max_bytes / 1_000_000:g} MB")
    try:
        parsed = parse_multilingual_terminology_bytes(
            content,
            filename,
            profile.target_langs,
            source_lang=profile.source_lang,
            default_target=profile.target_lang,
        )
        if not parsed:
            raise TerminologyError("术语表为空或没有非空 source")
        if len(parsed) > settings.upload_max_rows:
            raise HTTPException(
                status_code=413,
                detail={
                    "code": "multilingual_terminology_too_many_rows",
                    "message": "多语言术语条目超过安全上限",
                },
            )
        entries = project_resources.replace_multilingual_terminology(
            project_id,
            parsed,
        )
    except TerminologyError as exc:
        # The Integration API can safely relay these stable validation codes to
        # the browser.  In particular, a duplicate source must not be silently
        # overwritten because it can carry a conflicting translation.
        code = (
            "multilingual_terminology_duplicate_source"
            if "重复 source" in str(exc)
            else "multilingual_terminology_invalid"
        )
        raise HTTPException(
            status_code=400,
            detail={"code": code, "message": str(exc)},
        ) from exc
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _multilingual_response(entries, profile.target_langs)


@router.get(
    "/tables",
    response_model=TerminologyTablesResponse,
    summary="列出项目下并存的术语表",
)
async def list_terminology_tables(
    project_id: Annotated[str, Query(min_length=1)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> TerminologyTablesResponse:
    try:
        tables = project_resources.terminology_tables(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return TerminologyTablesResponse(tables=[TerminologyTableSummary(**item) for item in tables])


@router.post(
    "/tables/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=TerminologyTablesResponse,
    summary="新增或覆盖一张具名术语表（不影响其它表）",
)
async def upload_terminology_table(
    project_id: Annotated[str, Query(min_length=1)],
    alias: Annotated[str, Query(min_length=1, max_length=100)],
    file: Annotated[UploadFile, File()],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    settings: Annotated[Settings, Depends(get_settings)],
    target_lang: str | None = Query(None),
) -> TerminologyTablesResponse:
    try:
        profile = project_resources.profile(project_id)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    filename = file.filename or "glossary.csv"
    try:
        content = await file.read(settings.upload_max_bytes + 1)
    finally:
        await file.close()
    if len(content) > settings.upload_max_bytes:
        raise HTTPException(status_code=413, detail=f"术语表不得超过 {settings.upload_max_bytes / 1_000_000:g} MB")
    try:
        if target_lang:
            target_lang = target_lang.strip().lower()
        if target_lang and target_lang not in profile.target_langs:
            raise TerminologyError("所选目标语言不属于本项目，请切换工作语种后上传")
        parsed = parse_multilingual_terminology_bytes(content, filename, profile.target_langs, source_lang=profile.source_lang, default_target=target_lang or profile.target_lang)
        if len(parsed) > settings.upload_max_rows:
            raise HTTPException(413, detail="术语条目超过安全上限，请分批上传")
        if not parsed:
            raise TerminologyError("术语表为空或没有非空 source")
    except TerminologyError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "multilingual_terminology_invalid", "message": str(exc)},
        ) from exc
    try:
        result = project_resources.add_terminology_table(project_id, alias, parsed)
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    logger.info(
        "术语表已登记: project=%s alias=%s total=%d",
        project_id,
        result["alias"],
        result["total"],
    )
    return TerminologyTablesResponse(
        tables=[TerminologyTableSummary(**item) for item in result["tables"]]
    )


@router.delete(
    "/tables/{alias:path}",
    response_model=TerminologyTablesResponse,
    summary="删除一张术语表及其文件",
)
async def delete_terminology_table(
    alias: str,
    project_id: Annotated[str, Query(min_length=1)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> TerminologyTablesResponse:
    try:
        tables = project_resources.remove_terminology_table(project_id, alias)
    except TerminologyTableNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "terminology_table_not_found", "message": str(exc)},
        ) from exc
    return TerminologyTablesResponse(tables=[TerminologyTableSummary(**item) for item in tables])
