from __future__ import annotations

import logging
from contextlib import aclosing
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from app.config import get_settings
from app.dependencies import check_upload_fields
from app.errors import StyleGuideError
from app.schemas.editable_document import DocumentContentUpdate, EditableDocument
from app.schemas.style_guide import (
    StyleGuideInfoResponse,
    StyleGuideUploadResponse,
)
from app.services.languages import LanguageContractError
from app.services.project_service import (
    ProjectProfileError,
    ProjectResourceManager,
    StyleGuideVersionConflict,
    get_project_resource_manager,
)
from app.services.style_guide_service import (
    StyleGuideService,
    get_style_guide_service,
)
from app.services.vision_service import VisionService
from app.utils.file_parser import (
    extract_docx_images,
    parse_style_guide_bytes,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/style-guide", tags=["style-guide"])


_PREVIEW_LEN = 500


def _document(service: StyleGuideService) -> EditableDocument:
    return EditableDocument(
        filename=str(service.info()["filename"] or "style_guide.md"),
        content=service.get_rules(),
        version=service.version,
    )


@router.get("/content", response_model=EditableDocument)
async def get_style_guide_content(
    project_id: Annotated[str, Query(min_length=1)],
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    target_lang: str | None = None,
) -> EditableDocument:
    try:
        return _document(resources.style_guide(project_id, target_lang=target_lang))
    except LanguageContractError as exc:
        raise HTTPException(400, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(404, detail={"code": "document_not_found", "message": "项目或风格指南不存在"}) from exc


@router.put("/content", response_model=EditableDocument)
async def save_style_guide_content(
    request: DocumentContentUpdate,
    project_id: Annotated[str, Query(min_length=1)],
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    target_lang: str | None = None,
) -> EditableDocument:
    try:
        content = parse_style_guide_bytes(request.content.encode("utf-8"), "style_guide.md")
        saved = resources.replace_style_guide(
            project_id, content, target_lang=target_lang, expected_version=request.version,
        )
        return _document(saved)
    except StyleGuideVersionConflict as exc:
        raise HTTPException(409, detail={"code": "document_version_conflict", "message": str(exc)}) from exc
    except StyleGuideError as exc:
        raise HTTPException(400, detail={"code": "document_content_invalid", "message": str(exc)}) from exc
    except LanguageContractError as exc:
        raise HTTPException(400, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(404, detail={"code": "document_not_found", "message": "项目或风格指南不存在"}) from exc


async def _describe_embedded_images(raw: bytes, filename: str) -> str:
    """把 docx 内嵌图片交给多模态模型，返回可直接追加的参考文本。"""

    if Path(filename).suffix.lower() != ".docx":
        return ""
    try:
        images = extract_docx_images(raw)
    except Exception:  # 保留文档正文，跳过无法提取的图片
        logger.warning("提取风格指南图片失败", exc_info=True)
        return ""
    if not images:
        return ""
    notes: list[str] = []
    async with aclosing(VisionService(get_settings())) as service:
        for index, (mime, payload) in enumerate(images, 1):
            try:
                described = await service.analyze_image_bytes(payload, mime=mime)
            except (RuntimeError, OSError, ValueError) as exc:
                logger.warning("风格指南图片分析失败 index=%d type=%s", index, type(exc).__name__)
                continue
            if described:
                notes.append(f"### 图 {index}\n{described}")
    return "\n\n".join(notes)


@router.post(
    "/upload",
    dependencies=[Depends(check_upload_fields)],
    response_model=StyleGuideUploadResponse,
    summary="上传风格指南",
)
async def upload_style_guide(
    file: Annotated[UploadFile, File(description="风格指南文件，.txt / .md / .markdown / .docx")],
    svc: Annotated[StyleGuideService, Depends(get_style_guide_service)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填使用旧全局风格指南"),
    target_lang: str | None = None,
) -> StyleGuideUploadResponse:
    filename = file.filename or "style_guide"
    try:
        # 有界读取：解析器本身也会拒绝超限内容，但不能先把任意大的上传读进内存。
        max_bytes = get_settings().upload_max_bytes
        raw = await file.read(max_bytes + 1)
    finally:
        await file.close()

    if len(raw) > max_bytes:
        raise HTTPException(413, detail={"code": "upload_too_large", "message": f"风格指南不得超过 {max_bytes / 1_000_000:g} MB"})

    try:
        if target_lang is not None:
            if not project_id:
                raise HTTPException(400, detail="分语种指南必须指定项目")
            project_resources.style_target(project_resources.profile(project_id), target_lang)
        text = parse_style_guide_bytes(raw, filename)
        # T10：docx 里的截图常常承载界面文本与格式规则。识图是"尽力而为"——
        # 任何一张图失败都不影响风格指南本身加载。
        image_notes = await _describe_embedded_images(raw, filename)
        if image_notes:
            text = f"{text}\n\n## 图片参考（自动识别，仅供人工核对）\n{image_notes}"
        if project_id:
            svc = project_resources.replace_style_guide(project_id, text, filename=filename, target_lang=target_lang)
        else:
            svc.load(text, filename=filename)
    except LanguageContractError as exc:
        raise HTTPException(400, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except StyleGuideError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info = svc.info()
    return StyleGuideUploadResponse(
        filename=filename,
        char_count=int(info["char_count"]),
        line_count=int(info["line_count"]),
        message=f"风格指南加载成功 (loaded_at={info['loaded_at']})",
    )


@router.get(
    "",
    response_model=StyleGuideInfoResponse,
    summary="查询当前风格指南",
)
async def get_style_guide(
    svc: Annotated[StyleGuideService, Depends(get_style_guide_service)],
    project_resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    full: bool = False,
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填查询旧全局风格指南"),
    target_lang: str | None = None,
) -> StyleGuideInfoResponse:
    try:
        if project_id:
            svc = project_resources.style_guide(project_id, target_lang=target_lang)
        elif target_lang is not None:
            raise HTTPException(400, detail="分语种指南必须指定项目")
    except LanguageContractError as exc:
        raise HTTPException(400, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info = svc.info()
    rules = svc.get_rules()
    return StyleGuideInfoResponse(
        loaded=bool(info["loaded"]),
        legacy_shared=svc.legacy_shared,
        filename=info["filename"],  # type: ignore[arg-type]
        char_count=int(info["char_count"]),
        line_count=int(info["line_count"]),
        preview=rules[:_PREVIEW_LEN],
        rules=rules if full else None,
    )
