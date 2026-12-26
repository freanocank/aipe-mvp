"""翻译接口：批量翻译 + 文件上传 + 任务查询。

设计参考技术设计文档 §4.2 / §5.6。
"""

from __future__ import annotations

import csv
import io
import json
import logging
import uuid
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from app.config import get_settings
from app.dependencies import get_batch_processor
from app.schemas.translate import BatchTranslateResponse, TranslateRequest
from app.services.batch_processor import BatchProcessor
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
from app.utils.file_parser import parse_text_bytes

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/translate", tags=["translate"])


_MAX_TEXTS_PER_REQUEST = 5000  # 单次请求上限：超过应该走文件上传

_CSV_HEADER = [
    "source",
    "translation",
    "translation_reason",
    "status",
    "content_type",
    "terminology_used",
    "rag_references",
    "tm_exact_match_used",
    "tm_exact_match_source",
    "tm_exact_match_target",
    "tm_exact_match_status",
    "tm_exact_match_score",
    "web_references",
    "web_search_triggered",
    "image_analysis",
    "error_msg",
]


def _new_task_id() -> str:
    return uuid.uuid4().hex[:16]


def _translation_languages(
    *,
    project_id: str | None,
    source_lang: str | None,
    target_lang: str | None,
    resources: ProjectResourceManager,
) -> tuple[str, str]:
    if not project_id:
        try:
            return resolve_optional_language_pair(source_lang or "zh", target_lang or "en")
        except LanguageContractError as exc:
            raise HTTPException(status_code=422, detail=exc.to_detail()) from exc
    try:
        profile = resources.profile(project_id)
        return resolve_project_language_pair(
            project_source_lang=profile.source_lang,
            project_target_lang=profile.target_lang,
            project_target_langs=profile.target_langs,
            source_lang=source_lang or profile.source_lang,
            target_lang=target_lang or profile.target_lang,
        )
    except LanguageContractError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc
    except ProjectProfileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("", response_model=BatchTranslateResponse, summary="单句/批量翻译")
async def translate(
    request: TranslateRequest,
    processor: Annotated[BatchProcessor, Depends(get_batch_processor)],
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
) -> BatchTranslateResponse:
    if not request.texts:
        raise HTTPException(status_code=400, detail="texts 不能为空")
    if len(request.texts) > _MAX_TEXTS_PER_REQUEST:
        raise HTTPException(
            status_code=413,
            detail=f"单次请求超过上限 {_MAX_TEXTS_PER_REQUEST} 句，请改用 /translate/file",
        )
    # 与既有 protected_tokens 错误保持一致，只返回字段名，避免回显整批待译原文。
    for field in (
        "protected_tokens", "content_types", "dialog_ids", "speakers", "times",
        "addressees", "scene_ids", "relationship_stages", "scene_tones", "context_notes",
    ):
        values = getattr(request, field)
        if values is not None and len(values) != len(request.texts):
            raise HTTPException(status_code=422, detail=f"{field} 长度必须与 texts 一致")
    source_lang, target_lang = _translation_languages(
        project_id=request.project_id or processor.settings.default_project,
        source_lang=request.source_lang if "source_lang" in request.model_fields_set else None,
        target_lang=request.target_lang if "target_lang" in request.model_fields_set else None,
        resources=resources,
    )

    task_id = request.task_id or _new_task_id()
    logger.info(
        "translate 接收: task=%s total=%d batch=%d enable_rag=%s enable_web_search=%s enable_vision=%s use_tm_exact_match=%s",
        task_id,
        len(request.texts),
        request.batch_size,
        request.enable_rag,
        request.enable_web_search,
        request.enable_vision,
        request.use_tm_exact_match,
    )
    effective_dialog_mode = request.dialog_mode or bool(
        request.dialog_ids and any(request.dialog_ids)
    )
    return await processor.process(
        texts=request.texts,
        protected_tokens=request.protected_tokens,
        task_id=task_id,
        project_id=request.project_id,
        source_lang=source_lang,
        target_lang=target_lang,
        enable_rag=request.enable_rag,
        rag_threshold=(
            request.rag_threshold if "rag_threshold" in request.model_fields_set
            else processor.settings.rag_threshold
        ),
        rag_top_k=request.rag_top_k,
        rag_collection=request.rag_collection,
        batch_size=request.batch_size,
        content_types=request.content_types,
        dialog_ids=request.dialog_ids,
        speakers=request.speakers,
        times=request.times,
        addressees=request.addressees,
        scene_ids=request.scene_ids,
        relationship_stages=request.relationship_stages,
        scene_tones=request.scene_tones,
        context_notes=request.context_notes,
        dialog_mode=effective_dialog_mode,
        enable_web_search=request.enable_web_search,
        web_search_dense_threshold=request.web_search_dense_threshold,
        enable_vision=request.enable_vision,
        use_tm_exact_match=request.use_tm_exact_match,
    )


@router.post(
    "/file",
    response_model=BatchTranslateResponse,
    summary="文件上传翻译 (.txt/.csv/.xlsx/.json)",
)
async def translate_file(
    file: Annotated[UploadFile, File()],
    processor: Annotated[BatchProcessor, Depends(get_batch_processor)],
    resources: Annotated[ProjectResourceManager, Depends(get_project_resource_manager)],
    source_lang: str | None = Form(None, description="源语言代码"),
    target_lang: str | None = Form(None, description="目标语言代码"),
    batch_size: int = Form(50, ge=1, le=500),
    enable_rag: bool = Form(True),
    rag_threshold: float | None = Form(None, ge=0.0, le=1.0),
    rag_top_k: int = Form(3, ge=1, le=10),
    enable_cluster: bool = Form(True, description="是否启用结构聚类 + 整组翻译路径；关闭后所有句子走单句路径"),
    dialog_mode: bool = Form(
        False,
        description=(
            "对话模式：按 id 聚合并按 time 排序，整段对话一次 LLM 调用。"
            "开启后跳过去重和结构聚类；无 id 的行退化为单句路径。"
            "需要文件中包含 id / 说话人 / time 列；project workbook layout 声明"
            "固定 dialog_id 时会自动启用。"
        ),
    ),
    project_id: str | None = Form(None, description="项目档案 ID，如 wwm/zh-en；不填使用默认项目或旧全局状态"),
    rag_collection: str | None = Form(None, description="指定 RAG 检索的 Qdrant collection 名，不填则用默认值"),
    enable_web_search: bool = Form(
        False,
        description=(
            "启用外部网络搜索补充（博查）。仅在术语 0 命中且 RAG 弱召回时触发；"
            "需服务端 WEB_SEARCH_ENABLED=true 才生效。"
        ),
    ),
    web_search_dense_threshold: float | None = Form(
        None,
        ge=0.0,
        le=1.0,
        description="触发 Web 搜索的 dense top1 阈值；不填用配置默认 0.6",
    ),
    enable_vision: bool = Form(
        True,
        description="是否启用多模态模型对 Web 搜索配图进行分析；关闭后 image_analysis 始终为 None",
    ),
    use_tm_exact_match: bool = Form(
        False,
        description="是否直接采用 TM 精确源文匹配结果；命中则跳过 LLM 翻译，未命中照常翻译",
    ),
    task_id: str | None = Form(None),
) -> BatchTranslateResponse:
    filename = file.filename or "uploaded.txt"
    try:
        limit = get_settings().upload_max_bytes
        raw = await file.read(limit + 1)
        if len(raw) > limit:
            raise HTTPException(status_code=413, detail="待译文件超过上传上限")
    finally:
        await file.close()

    content_scope = None
    effective_project_id = project_id or processor.settings.default_project
    if effective_project_id:
        try:
            content_scope = resources.profile(effective_project_id).content_scope
        except ProjectProfileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    source_lang, target_lang = _translation_languages(
        project_id=project_id or processor.settings.default_project,
        source_lang=source_lang,
        target_lang=target_lang,
        resources=resources,
    )

    try:
        items = parse_text_bytes(raw, filename, content_scope=content_scope, source_lang=source_lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not items:
        raise HTTPException(status_code=400, detail="文件中未解析到任何待译文本")

    if len(items) > get_settings().upload_max_rows:
        raise HTTPException(status_code=413, detail="待译文件超过行数上限")
    texts = [item["source"] for item in items]
    content_types = [item.get("content_type") for item in items]

    profile_layout = (
        content_scope.get("workbook_layout")
        if isinstance(content_scope, dict)
        else None
    )
    effective_dialog_mode = dialog_mode or (
        isinstance(profile_layout, dict)
        and any(item.get("dialog_id") for item in items)
    )
    dialog_ids = speakers = times = None
    addressees = scene_ids = relationship_stages = scene_tones = context_notes = None
    if effective_dialog_mode:
        dialog_ids = [item.get("dialog_id") for item in items]
        speakers = [item.get("speaker") for item in items]
        times = [item.get("time") for item in items]
        addressees = [item.get("addressee") for item in items]
        scene_ids = [item.get("scene_id") for item in items]
        relationship_stages = [item.get("relationship_stage") for item in items]
        scene_tones = [item.get("scene_tone") for item in items]
        context_notes = [item.get("context_note") for item in items]
        if not any(dialog_ids):
            raise HTTPException(
                status_code=400,
                detail="dialog_mode=True 但文件中未找到 id / 对话编号 列，无法按对话聚合",
            )

    tid = task_id or _new_task_id()
    logger.info(
        "translate/file 接收: task=%s filename=%s total=%d enable_cluster=%s dialog_mode=%s enable_web_search=%s enable_vision=%s use_tm_exact_match=%s",
        tid,
        filename,
        len(texts),
        enable_cluster,
        effective_dialog_mode,
        enable_web_search,
        enable_vision,
        use_tm_exact_match,
    )
    return await processor.process(
        texts=texts,
        task_id=tid,
        project_id=project_id,
        source_lang=source_lang,
        target_lang=target_lang,
        enable_rag=enable_rag,
        rag_threshold=processor.settings.rag_threshold if rag_threshold is None else rag_threshold,
        rag_top_k=rag_top_k,
        rag_collection=rag_collection,
        batch_size=batch_size,
        content_types=content_types,
        enable_cluster=enable_cluster,
        dialog_ids=dialog_ids,
        speakers=speakers,
        times=times,
        addressees=addressees,
        scene_ids=scene_ids,
        relationship_stages=relationship_stages,
        scene_tones=scene_tones,
        context_notes=context_notes,
        dialog_mode=effective_dialog_mode,
        enable_web_search=enable_web_search,
        web_search_dense_threshold=web_search_dense_threshold,
        enable_vision=enable_vision,
        use_tm_exact_match=use_tm_exact_match,
    )


@router.get(
    "/task/{task_id}",
    response_model=BatchTranslateResponse,
    summary="查询批量任务状态与结果",
)
async def get_task(
    task_id: str,
    processor: Annotated[BatchProcessor, Depends(get_batch_processor)],
) -> BatchTranslateResponse:
    resp = processor.get_task_status(task_id)
    if resp is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
    return resp


@router.get(
    "/task/{task_id}/csv",
    summary="导出任务结果为 CSV（含 TM 精确匹配标记列）",
)
async def export_task_csv(
    task_id: str,
    processor: Annotated[BatchProcessor, Depends(get_batch_processor)],
) -> StreamingResponse:
    resp = processor.get_task_status(task_id)
    if resp is None:
        raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")

    buf = io.StringIO()
    # utf-8-sig 让 Excel 直接识别为 UTF-8。
    writer = csv.writer(buf)
    writer.writerow(_CSV_HEADER)
    for r in resp.results:
        term_json = json.dumps(r.terminology_used, ensure_ascii=False) if r.terminology_used else ""
        rag_json = (
            json.dumps(r.rag_references, ensure_ascii=False) if r.rag_references else ""
        )
        web_json = (
            json.dumps(r.web_references, ensure_ascii=False) if r.web_references else ""
        )
        web_triggered = "" if r.web_search_triggered is None else str(r.web_search_triggered).lower()
        writer.writerow(
            [
                r.source,
                r.translation,
                r.translation_reason or "",
                r.status,
                r.content_type or "",
                term_json,
                rag_json,
                str(r.tm_exact_match_used).lower(),
                r.tm_exact_match_source or "",
                r.tm_exact_match_target or "",
                r.tm_exact_match_status or "",
                "" if r.tm_exact_match_score is None else str(r.tm_exact_match_score),
                web_json,
                web_triggered,
                r.image_analysis or "",
                r.error_msg or "",
            ]
        )
    data = ("﻿" + buf.getvalue()).encode("utf-8")
    # 文件名可能含中文等非 latin-1 字符，HTTP 头只能用 latin-1 编码，
    # 故用 RFC 5987 的 filename* 做 UTF-8 百分号编码；ASCII 回退也需可编码。
    filename = f"{task_id}.csv"
    quoted = quote(filename)
    ascii_fallback = filename.encode("ascii", "ignore").decode("ascii") or "task.csv"
    return StreamingResponse(
        io.BytesIO(data),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": (
                f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quoted}"
            ),
        },
    )
