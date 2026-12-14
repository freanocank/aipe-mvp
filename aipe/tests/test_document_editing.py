import asyncio
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.knowledge_documents import get_knowledge_document, save_knowledge_document
from app.api.style_guide import get_style_guide_content, save_style_guide_content
from app.schemas.editable_document import DocumentContentUpdate
from app.services.knowledge_base_service import (
    KnowledgeBaseRegistry,
    chunks_to_corpus_entries,
)
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.utils.knowledge_parser import parse_and_chunk_knowledge

SETTINGS = SimpleNamespace(upload_max_bytes=1024 * 1024, kb_chunk_size=200, kb_chunk_overlap=30, kb_max_extracted_chars=10000, kb_max_chunks=100)


class RAG:
    def __init__(self):
        self.points = []
        self.fail = False

    async def index(self, entries, **kwargs):
        await asyncio.sleep(0)
        for entry in entries:
            index = entry.metadata["chunk_index"]
            point = SimpleNamespace(id=index, vector=[0.1], payload={"source": entry.source, "content": entry.source, "metadata": entry.metadata, "disabled": entry.metadata["disabled"]})
            self.points = [old for old in self.points if old.id != index] + [point]
            if self.fail:
                raise RuntimeError("embedding failed after partial write")
        return len(entries)

    async def read_knowledge_file_points(self, *args, **kwargs):
        return list(self.points)

    async def delete_knowledge_file_points(self, *args, from_chunk=None, **kwargs):
        self.points = [p for p in self.points if p.id < from_chunk] if from_chunk is not None else []

    async def restore_knowledge_file_points(self, *args, points, **kwargs):
        self.points = points


@pytest.fixture
def kb(tmp_path, monkeypatch):
    registry = KnowledgeBaseRegistry(tmp_path / "kb.json", game_collection="game", l10n_collection="l10n")
    monkeypatch.setattr("app.api.knowledge_documents.get_knowledge_base_registry", lambda: registry)
    raw = ("# Original\n\n" + "Old rules. " * 70).encode()
    chunks = parse_and_chunk_knowledge(raw, "guide.md", chunk_size=200, chunk_overlap=30)
    record = replace(registry.prepare_file(kb_type="game", filename="guide.md", content_type="text/markdown", raw=raw, chunks=len(chunks), source_lang="zh", target_lang="en"), alias="已改名指南", disabled=True)
    registry.save_file(record)
    registry.save_source(record, raw)
    return registry, record, raw, chunks


@pytest.mark.asyncio
async def test_style_create_edit_reload_and_stale_version(tmp_path):
    registry = ProjectRegistry(tmp_path)
    project_id, _ = registry.create(name="Guide editing", source_lang="zh", target_lang="en", qdrant_collection="test")
    resources = ProjectResourceManager(registry)
    initial = await get_style_guide_content(project_id, resources)
    assert initial.content == ""
    saved = await save_style_guide_content(DocumentContentUpdate(content="# Rules\n\nKeep labels short.", version=initial.version), project_id, resources)
    assert saved.content.startswith("# Rules")
    assert resources.style_guide(project_id).get_rules() == saved.content
    restarted = ProjectResourceManager(ProjectRegistry(tmp_path))
    assert (await get_style_guide_content(project_id, restarted)).content == saved.content
    with pytest.raises(HTTPException) as conflict:
        await save_style_guide_content(DocumentContentUpdate(content="stale overwrite", version=initial.version), project_id, resources)
    assert conflict.value.status_code == 409
    assert (await get_style_guide_content(project_id, resources)).content == saved.content
    with pytest.raises(HTTPException) as empty:
        await save_style_guide_content(DocumentContentUpdate(content="  ", version=saved.version), project_id, resources)
    assert empty.value.status_code == 400


@pytest.mark.asyncio
async def test_kb_save_removes_stale_chunks_retains_identity_flags_and_original_reupload(kb):
    registry, item, raw, chunks = kb
    rag = RAG()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    assert len(rag.points) > 1
    opened = await get_knowledge_document(item.id, rag)
    assert opened.content.encode() == raw
    assert not opened.recovered
    content = "# Updated\n\nNew rules only."
    saved = await save_knowledge_document(item.id, DocumentContentUpdate(content=content, version=opened.version), rag, SETTINGS)
    assert len(rag.points) == 1
    assert rag.points[0].payload["content"] == "New rules only."
    assert rag.points[0].payload["disabled"] is True
    record = registry.get("game").files[0]
    assert (record.id, record.alias, record.disabled) == (item.id, item.alias, item.disabled)
    assert record.sha256 == hashlib.sha256(content.encode()).hexdigest()
    assert registry.source_path(record).read_text() == content
    assert (await get_knowledge_document(item.id, rag)).content == saved.content
    reupload = registry.available_upload_record(item)
    assert reupload.id != record.id
    assert reupload.sha256 == item.sha256


@pytest.mark.asyncio
async def test_kb_failure_restores_points_and_metadata(kb):
    registry, item, raw, chunks = kb
    rag = RAG()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    before = list(rag.points)
    rag.fail = True
    with pytest.raises(HTTPException) as failure:
        await save_knowledge_document(item.id, DocumentContentUpdate(content="# Failing\n\nnew text", version=item.sha256), rag, SETTINGS)
    assert failure.value.status_code == 502
    assert rag.points == before
    assert registry.get("game").files[0] == item
    assert (await get_knowledge_document(item.id, rag)).content.encode() == raw


@pytest.mark.asyncio
async def test_kb_serializes_edits_and_recovers_legacy_markdown(kb):
    registry, item, raw, chunks = kb
    rag = RAG()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    registry.source_path(item).unlink()
    restored = await get_knowledge_document(item.id, rag)
    assert restored.recovered is True
    assert "Old rules." in restored.content
    edits = await asyncio.gather(*(save_knowledge_document(item.id, DocumentContentUpdate(content=f"# New\n\nVersion {i}", version=item.sha256), rag, SETTINGS) for i in range(2)), return_exceptions=True)
    assert sum(isinstance(result, HTTPException) and result.status_code == 409 for result in edits) == 1
    assert (await get_knowledge_document(item.id, rag)).recovered is False


@pytest.mark.asyncio
async def test_kb_rejects_empty_non_markdown_and_incomplete_legacy(kb):
    registry, item, raw, chunks = kb
    rag = RAG()
    with pytest.raises(HTTPException) as empty:
        await save_knowledge_document(item.id, DocumentContentUpdate(content="  ", version=item.sha256), rag, SETTINGS)
    assert empty.value.status_code == 400
    registry.source_path(item).unlink()
    with pytest.raises(HTTPException) as incomplete:
        await get_knowledge_document(item.id, rag)
    assert incomplete.value.status_code == 409
    registry.replace_content_record(replace(item, filename="table.csv"))
    with pytest.raises(HTTPException) as unsupported:
        await get_knowledge_document(item.id, rag)
    assert unsupported.value.status_code == 400


@pytest.mark.asyncio
async def test_real_qdrant_client_disable_shrink_and_restore_preserves_other_files():
    from qdrant_client import AsyncQdrantClient, models

    from app.services.rag_service import RAGService
    client = AsyncQdrantClient(":memory:")
    settings = SimpleNamespace(qdrant_collection="docs", rag_threshold=0.2, rag_top_k=3, rag_dense_prefetch=10, rag_sparse_prefetch=10)
    service = RAGService(settings, None)
    service._client_instance = client
    service._client_loop = asyncio.get_running_loop()
    try:
        await client.create_collection("docs", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
        await client.upsert("docs", points=[models.PointStruct(id=i, vector=[0.5, 0.5], payload={"content": f"text {i}", "metadata": {"file_id": "target" if i < 2 else "other", "chunk_index": i}}) for i in range(3)])
        await service.set_knowledge_file_disabled("docs", file_id="target", disabled=True)
        snapshot = await service.read_knowledge_file_points("docs", file_id="target", with_vectors=True)
        assert len(snapshot) == 2
        assert all(point.payload["disabled"] for point in snapshot)
        await service.delete_knowledge_file_points("docs", file_id="target", from_chunk=1)
        assert len(await service.read_knowledge_file_points("docs", file_id="target")) == 1
        await service.restore_knowledge_file_points("docs", file_id="target", points=snapshot)
        assert len(await service.read_knowledge_file_points("docs", file_id="target")) == 2
        other = await service.read_knowledge_file_points("docs", file_id="other")
        assert len(other) == 1 and "disabled" not in other[0].payload
    finally:
        await client.close()
