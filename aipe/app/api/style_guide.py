from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from app.config import get_settings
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


def _project_document(resources: ProjectResourceManager, project_id: str, target_lang: str | None) -> EditableDocument:
    # Re-read persisted content so another save or upload cannot be hidden by cache.
    profile = resources.registry.refresh(project_id)
    resources.evict(profile)
    service = resources.style_guide(project_id, target_lang=target_lang)
    content = service.get_rules()
    return EditableDocument(
        filename=str(service.info()["filename"] or "style_guide.md"),
        content=content,
        version=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )


@router.get("/content", response_model=EditableDocument)
async def get_style_guide_content(
    project_id: str = Query(min_length=1),
    resources: ProjectResourceManager = Depends(get_project_resource_manager),
    target_lang: str | None = None,
) -> EditableDocument:
    try:
        return _project_document(resources, project_id, target_lang)
    except LanguageContractError as exc:
        raise HTTPException(400, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(404, detail={"code": "document_not_found", "message": "项目或风格指南不存在"}) from exc


@router.put("/content", response_model=EditableDocument)
async def save_style_guide_content(
    request: DocumentContentUpdate,
    project_id: str = Query(min_length=1),
    resources: ProjectResourceManager = Depends(get_project_resource_manager),
    target_lang: str | None = None,
) -> EditableDocument:
    try:
        current = _project_document(resources, project_id, target_lang)
        if current.version != request.version:
            raise HTTPException(409, detail={"code": "document_version_conflict", "message": "文档已被其他人修改，请保留当前修改并重新打开最新版本"})
        content = parse_style_guide_bytes(request.content.encode("utf-8"), "style_guide.md")
        resources.replace_style_guide(project_id, content, filename=current.filename, target_lang=target_lang)
        return _project_document(resources, project_id, target_lang)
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
    except Exception:  # noqa: BLE001 - 识图属于增强能力，绝不阻断上传
        return ""
    if not images:
        return ""
    service = VisionService(get_settings())
    notes: list[str] = []
    for index, (mime, payload) in enumerate(images, 1):
        try:
            described = await service.analyze_image_bytes(payload, mime=mime)
        except Exception:  # noqa: BLE001
            continue
        if described:
            notes.append(f"### 图 {index}\n{described}")
    return "\n\n".join(notes)


@router.post(
    "/upload",
    response_model=StyleGuideUploadResponse,
    summary="上传风格指南",
)
async def upload_style_guide(
    file: UploadFile = File(..., description="风格指南文件，.txt / .md / .markdown / .docx"),
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填使用旧全局风格指南"),
    svc: StyleGuideService = Depends(get_style_guide_service),
    project_resources: ProjectResourceManager = Depends(get_project_resource_manager),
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
    full: bool = False,
    project_id: str | None = Query(None, description="项目档案 ID，如 wwm/zh-en；不填查询旧全局风格指南"),
    svc: StyleGuideService = Depends(get_style_guide_service),
    project_resources: ProjectResourceManager = Depends(get_project_resource_manager),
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
