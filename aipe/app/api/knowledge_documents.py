from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException

from app.config import Settings, get_settings
from app.schemas.editable_document import DocumentContentUpdate, EditableDocument
from app.services.knowledge_base_service import (
    KnowledgeBaseRegistry,
    KnowledgeFile,
    chunks_to_corpus_entries,
    get_knowledge_base_registry,
)
from app.services.rag_service import RAGService, get_rag_service
from app.utils.knowledge_parser import KnowledgeParseError, parse_and_chunk_knowledge

router = APIRouter()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def knowledge_operation(registry: KnowledgeBaseRegistry) -> AsyncIterator[None]:
    async with registry.operation_lock:
        with registry.try_claim() as acquired:
            if not acquired:
                raise HTTPException(409, detail="知识库正在更新，请稍后重试")
            yield


@asynccontextmanager
async def vector_change(
    svc: RAGService, collection: str, item: KnowledgeFile, action: Literal["upload", "edit", "delete", "toggle"]
) -> AsyncIterator[None]:
    """Keep the collection reserved through metadata commit and any compensation."""
    revisions = getattr(svc, "revisions", None)
    with revisions.writing(collection) if revisions else nullcontext():
        previous = None
        if action in ("edit", "delete"):
            try:
                previous = await svc.read_knowledge_file_points(collection, file_id=item.id, with_vectors=True)
            except Exception as exc:
                raise HTTPException(502, detail="无法读取原有检索内容，本次操作未执行") from exc
        try:
            yield
        except (Exception, asyncio.CancelledError) as exc:
            try:
                if action == "upload":
                    await svc.delete_knowledge_file_points(collection, file_id=item.id)
                elif action == "toggle":
                    await svc.set_knowledge_file_disabled(collection, file_id=item.id, disabled=item.disabled)
                else:
                    await svc.restore_knowledge_file_points(collection, file_id=item.id, points=previous)
            except Exception as rollback:
                logger.error("知识库恢复失败 file_id=%s type=%s", item.id, type(rollback).__name__)
                raise HTTPException(502, detail="知识库操作及恢复均失败，请联系管理员核对检索内容") from rollback
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("已撤回未完成的知识库操作 action=%s type=%s", action, type(exc).__name__)
            raise HTTPException(502, detail="知识库更新失败，已撤回检索内容的改动") from exc


def _verified_source(path: Path, item: KnowledgeFile) -> bytes | None:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    if hashlib.sha256(raw).hexdigest() != item.sha256:
        raise HTTPException(409, detail="原稿与登记的版本不一致，请检查文件后重试")
    return raw


def _file(registry, file_id):
    for kb in registry.list():
        for item in kb.files:
            if item.id == file_id:
                if Path(item.filename).suffix.lower() not in {".md", ".markdown"}:
                    raise HTTPException(400, detail={"code": "document_not_editable", "message": "仅支持编辑 Markdown 正文"})
                return kb, item
    raise HTTPException(404, detail={"code": "kb_file_not_found", "message": "知识库文件不存在"})


def recover_markdown(points, expected_chunks: int) -> str:
    """Legacy uploads retained extracted text only; never represent it as original MD."""
    chunks = sorted((point.payload or {} for point in points), key=lambda payload: payload.get("metadata", {}).get("chunk_index", -1))
    if not chunks or [p.get("metadata", {}).get("chunk_index") for p in chunks] != list(range(expected_chunks)):
        raise HTTPException(409, detail={"code": "kb_content_unavailable", "message": "历史正文不完整，无法恢复"})
    sections: list[str] = []
    previous_title = object()
    body = ""
    for chunk in chunks:
        title = chunk.get("metadata", {}).get("title")
        text = chunk.get("content") or chunk.get("source") or ""
        if title != previous_title:
            if body:
                sections.append(body)
            body = f"## {title}\n\n{text}" if title else text
        else:
            # Chunk overlap was normalized at ingestion. Only remove an exact
            # suffix/prefix match; formatting of the original file is unrecoverable.
            overlap = next((n for n in range(min(len(body), len(text)), 0, -1) if body.endswith(text[:n])), 0)
            body += text[overlap:] if overlap else "\n\n" + text
        previous_title = title
    if body:
        sections.append(body)
    return "\n\n".join(sections)


async def _read(registry, kb, item, svc):
    raw = _verified_source(registry.source_path(item), item)
    recovered = raw is None
    if raw is None:
        points = await svc.read_knowledge_file_points(kb.collection, file_id=item.id)
        content = recover_markdown(points, item.chunks)
    else:
        content = raw.decode("utf-8-sig")
    return EditableDocument(filename=item.filename, content=content, version=item.sha256, recovered=recovered)


@router.get("/files/{file_id}/content", response_model=EditableDocument)
async def get_knowledge_document(
    file_id: str,
    svc: Annotated[RAGService, Depends(get_rag_service)],
) -> EditableDocument:
    registry = get_knowledge_base_registry()
    async with knowledge_operation(registry):
        kb, item = _file(registry, file_id)
        return await _read(registry, kb, item, svc)


@router.put("/files/{file_id}/content", response_model=EditableDocument)
async def save_knowledge_document(
    file_id: str,
    request: DocumentContentUpdate,
    svc: Annotated[RAGService, Depends(get_rag_service)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EditableDocument:
    raw = request.content.encode("utf-8")
    if len(raw) > settings.upload_max_bytes:
        raise HTTPException(413, detail={"code": "upload_too_large", "message": "文档超过大小限制"})
    registry = get_knowledge_base_registry()
    async with knowledge_operation(registry):
        kb, item = _file(registry, file_id)
        if request.version != item.sha256:
            raise HTTPException(409, detail={"code": "document_version_conflict", "message": "文档已更新，请重新打开最新版本"})
        try:
            chunks = parse_and_chunk_knowledge(raw, item.filename, chunk_size=settings.kb_chunk_size, chunk_overlap=settings.kb_chunk_overlap, max_extracted_chars=settings.kb_max_extracted_chars, max_chunks=settings.kb_max_chunks)
        except (KnowledgeParseError, ValueError) as exc:
            raise HTTPException(400, detail={"code": "document_content_invalid", "message": str(exc)}) from exc
        updated = replace(item, sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw), chunks=len(chunks))
        _verified_source(registry.source_path(item), item)
        with registry.staged_source(updated, raw):
            async with vector_change(svc, kb.collection, item, "edit"):
                indexed = await svc.index(chunks_to_corpus_entries(chunks, file=updated), collection=kb.collection, wait=True)
                if indexed != len(chunks):
                    raise RuntimeError("知识库正文未完整入库")
                await svc.delete_knowledge_file_points(kb.collection, file_id=file_id, from_chunk=len(chunks))
                registry.replace_content_record(updated)
        return EditableDocument(filename=updated.filename, content=request.content, version=updated.sha256)
