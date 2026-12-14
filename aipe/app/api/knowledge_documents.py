from __future__ import annotations

import hashlib
import logging
from dataclasses import replace
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from app.config import Settings, get_settings
from app.schemas.editable_document import DocumentContentUpdate, EditableDocument
from app.services.knowledge_base_service import (
    chunks_to_corpus_entries,
    get_knowledge_base_registry,
)
from app.services.rag_service import RAGService, get_rag_service
from app.utils.knowledge_parser import KnowledgeParseError, parse_and_chunk_knowledge

router = APIRouter()
logger = logging.getLogger(__name__)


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
    path = registry.source_path(item)
    recovered = not path.exists()
    content = recover_markdown(await svc.read_knowledge_file_points(kb.collection, file_id=item.id), item.chunks) if recovered else path.read_bytes().decode("utf-8-sig")
    return EditableDocument(filename=item.filename, content=content, version=item.sha256, recovered=recovered)


@router.get("/files/{file_id}/content", response_model=EditableDocument)
async def get_knowledge_document(file_id: str, svc: RAGService = Depends(get_rag_service)) -> EditableDocument:
    registry = get_knowledge_base_registry()
    async with registry.operation_lock:
        kb, item = _file(registry, file_id)
        return await _read(registry, kb, item, svc)


@router.put("/files/{file_id}/content", response_model=EditableDocument)
async def save_knowledge_document(
    file_id: str, request: DocumentContentUpdate,
    svc: RAGService = Depends(get_rag_service), settings: Settings = Depends(get_settings),
) -> EditableDocument:
    raw = request.content.encode("utf-8")
    if len(raw) > settings.upload_max_bytes:
        raise HTTPException(413, detail={"code": "upload_too_large", "message": "文档超过大小限制"})
    registry = get_knowledge_base_registry()
    async with registry.operation_lock:
        kb, item = _file(registry, file_id)
        if request.version != item.sha256:
            raise HTTPException(409, detail={"code": "document_version_conflict", "message": "文档已更新，请重新打开最新版本"})
        try:
            chunks = parse_and_chunk_knowledge(raw, item.filename, chunk_size=settings.kb_chunk_size, chunk_overlap=settings.kb_chunk_overlap, max_extracted_chars=settings.kb_max_extracted_chars, max_chunks=settings.kb_max_chunks)
        except (KnowledgeParseError, ValueError) as exc:
            raise HTTPException(400, detail={"code": "document_content_invalid", "message": str(exc)}) from exc
        updated = replace(item, sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw), chunks=len(chunks))
        snapshot = await svc.read_knowledge_file_points(kb.collection, file_id=file_id, with_vectors=True)
        # Store an immutable source revision first, then update vectors. Registry
        # commit is last; failures restore all original points, including flags.
        registry.save_source(updated, raw)
        try:
            indexed = await svc.index(chunks_to_corpus_entries(chunks, file=updated), collection=kb.collection, wait=True)
            if indexed != len(chunks):
                raise RuntimeError("知识库正文未完整入库")
            await svc.delete_knowledge_file_points(kb.collection, file_id=file_id, from_chunk=len(chunks))
            registry.replace_content_record(updated)
        except Exception as exc:
            try:
                await svc.restore_knowledge_file_points(kb.collection, file_id=file_id, points=snapshot)
            except Exception:
                logger.exception("Knowledge document rollback failed for %s", file_id)
                raise HTTPException(502, detail="保存失败，检索内容恢复失败，请联系管理员；原稿仍保留") from exc
            raise HTTPException(502, detail="保存失败，已保留原稿并恢复原有检索内容，请重试") from exc
        return EditableDocument(filename=updated.filename, content=request.content, version=updated.sha256)
