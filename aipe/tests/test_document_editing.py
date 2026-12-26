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
    registry, item, _, chunks = kb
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
    registry, item, _, _ = kb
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


def test_concurrent_style_saves_only_accept_one_version(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from app.api import style_guide

    registry = ProjectRegistry(tmp_path)
    pid, _ = registry.create(name="Version", source_lang="zh", target_lang="en", qdrant_collection="test")
    initial = asyncio.run(get_style_guide_content(pid, ProjectResourceManager(registry)))
    rendezvous = Barrier(2)
    parse = style_guide.parse_style_guide_bytes

    def parse_at_same_time(*args, **kwargs):
        content = parse(*args, **kwargs)
        rendezvous.wait(timeout=4)
        return content

    monkeypatch.setattr(style_guide, "parse_style_guide_bytes", parse_at_same_time)

    def write(text):
        manager = ProjectResourceManager(ProjectRegistry(tmp_path))
        try:
            saved = asyncio.run(save_style_guide_content(
                DocumentContentUpdate(content=text, version=initial.version), pid, manager
            ))
            assert saved.content == text
            return 200
        except HTTPException as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(write, ["# Rules A", "# Rules B"])) == [200, 409]


def test_editing_a_shared_guide_creates_only_a_project_override(tmp_path):
    import json

    registry = ProjectRegistry(tmp_path / "projects")
    pid, profile = registry.create(name="Guide", source_lang="en", target_lang="de", qdrant_collection="app")
    shared = tmp_path / "shared.md"
    shared.write_text("# Shared")
    path = profile.profile_dir / "profile.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "style_guide": str(shared)}))
    manager = ProjectResourceManager(registry)
    assert manager.style_guide(pid).get_rules() == "# Shared"
    manager.replace_style_guide(pid, "# Local only")
    assert shared.read_text() == "# Shared"
    assert ProjectResourceManager(ProjectRegistry(tmp_path / "projects")).style_guide(pid).get_rules() == "# Local only"


async def _upload_kb(rag, data, name="items.md"):
    from io import BytesIO

    from fastapi import UploadFile

    from app.api.knowledge_base import upload_knowledge_base
    return await upload_knowledge_base(
        UploadFile(BytesIO(data), filename=name), rag, SETTINGS,
        kb_type="game", type_=None, source_lang="zh", target_lang="en",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["partial", "short", "save", "cancel"])
async def test_unsuccessful_kb_upload_never_leaves_unpublished_matching_chunks(tmp_path, monkeypatch, failure):
    from app.services.knowledge_base_service import KnowledgeBaseError
    registry = KnowledgeBaseRegistry(tmp_path / "kb.json", game_collection="game", l10n_collection="l10n")
    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: registry)
    data = ("# Items\n\n" + "Unpublished. " * 50).encode()

    class Partial(RAG):
        async def index(self, entries, **kwargs):
            n = await super().index(entries[:1] if failure != "save" else entries)
            if failure == "partial":
                raise RuntimeError("PRIVATE_GATEWAY_MESSAGE")
            if failure == "cancel":
                raise asyncio.CancelledError()
            return n

    if failure == "save":
        def fail(_items):
            raise KnowledgeBaseError("PRIVATE_REGISTRY_DETAIL")
        monkeypatch.setattr(registry, "_write_unlocked", fail)
    rag = Partial()
    with pytest.raises(asyncio.CancelledError if failure == "cancel" else HTTPException) as raised:
        await _upload_kb(rag, data)
    assert "PRIVATE_" not in str(raised.value)
    assert not registry.get("game").files
    assert not rag.points
    assert not list(tmp_path.rglob("*.md"))


@pytest.mark.asyncio
async def test_duplicate_kb_upload_does_not_reindex_or_change_chunking(kb, monkeypatch):
    registry, item, raw, _ = kb
    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: registry)
    rag = RAG()
    response = await _upload_kb(rag, raw, "renamed.md")
    assert response.deduplicated and response.indexed == 0
    assert not rag.points
    assert response.file.disabled and response.file.filename == item.filename
    assert response.total_chunks == item.chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["enable", "delete", "edit"])
async def test_kb_metadata_failure_restores_prior_visible_state(kb, monkeypatch, operation):
    from app.api.knowledge_base import delete_knowledge_file, update_knowledge_file
    from app.schemas.knowledge_base import KnowledgeFileUpdateRequest
    registry, item, raw, chunks = kb
    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: registry)

    class Toggle(RAG):
        async def set_knowledge_file_disabled(self, collection, *, file_id, disabled):
            for point in self.points:
                point.payload["disabled"] = disabled
            return True

    rag = Toggle()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    contents = [p.payload["content"] for p in rag.points]

    def fail(_items):
        raise OSError("PRIVATE_STORAGE_DETAIL")

    monkeypatch.setattr(registry, "_write_unlocked", fail)
    with pytest.raises(HTTPException) as raised:
        if operation == "enable":
            await update_knowledge_file(item.id, KnowledgeFileUpdateRequest(disabled=False), rag)
        elif operation == "delete":
            await delete_knowledge_file(item.id, rag)
        else:
            request = DocumentContentUpdate(content="# New\n\nUpdated draft", version=item.sha256)
            await save_knowledge_document(item.id, request, rag, SETTINGS)
    assert raised.value.status_code in {500, 502}
    assert "PRIVATE_" not in str(raised.value)
    assert [p.payload["content"] for p in rag.points] == contents
    assert all(p.payload["disabled"] for p in rag.points)
    assert registry.get("game").files == (item,)
    assert registry.source_path(item).read_bytes() == raw
    assert list(registry.source_path(item).parent.glob("*.md")) == [registry.source_path(item)]


@pytest.mark.asyncio
async def test_cancelled_knowledge_edit_restores_previous_points(kb):
    registry, item, raw, chunks = kb
    class Cancel(RAG):
        stop = False

        async def index(self, entries, **kwargs):
            n = await super().index(entries, **kwargs)
            if self.stop:
                raise asyncio.CancelledError()
            return n

    rag = Cancel()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    rag.stop = True
    before = list(rag.points)
    with pytest.raises(asyncio.CancelledError):
        await save_knowledge_document(
            item.id, DocumentContentUpdate(content="# Cancel\n\nnew content", version=item.sha256), rag, SETTINGS
        )
    assert rag.points == before and registry.source_path(item).read_bytes() == raw
    assert registry.get("game").files == (item,)


@pytest.mark.asyncio
async def test_knowledge_source_is_verified_before_edit(kb):
    registry, item, _, _ = kb
    registry.source_path(item).write_bytes(b"# unrelated source")
    with pytest.raises(HTTPException) as changed:
        await get_knowledge_document(item.id, RAG())
    assert changed.value.status_code == 409


@pytest.mark.asyncio
async def test_two_registry_instances_cannot_commit_overlapping_updates(kb, monkeypatch):
    registry, item, _, chunks = kb
    other = KnowledgeBaseRegistry(registry.path, game_collection="game", l10n_collection="l10n")
    selected = iter([registry, other])
    monkeypatch.setattr("app.api.knowledge_documents.get_knowledge_base_registry", lambda: next(selected))
    rag = RAG()
    await rag.index(chunks_to_corpus_entries(chunks, file=item))
    outcomes = await asyncio.gather(*(
        save_knowledge_document(
            item.id, DocumentContentUpdate(content=f"# Entry\n\nVersion {n}", version=item.sha256), rag, SETTINGS
        ) for n in range(2)
    ), return_exceptions=True)
    assert sum(isinstance(r, HTTPException) and r.status_code == 409 for r in outcomes) == 1
    current = registry.get("game").files[0]
    assert rag.points[0].payload["content"] in registry.source_path(current).read_text()


@pytest.mark.parametrize("change", [None, {"disabled": "false"}, {"kb_type": "wrong"}, {"chunks": -1}, {"alias": 7}])
def test_broken_knowledge_registry_fails_closed_before_an_edit(kb, change):
    import json
    from dataclasses import asdict

    from app.services.knowledge_base_service import KnowledgeBaseError
    registry, item, _, _ = kb
    payload = None if change is None else {"version": 1, "files": [{**asdict(item), **change}]}
    invalid = json.dumps(payload)
    registry.path.write_text(invalid)
    with pytest.raises(KnowledgeBaseError):
        registry.get("game")
    assert registry.path.read_text() == invalid
