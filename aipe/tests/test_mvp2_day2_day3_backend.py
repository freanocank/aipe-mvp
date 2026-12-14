from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from starlette.datastructures import Headers, UploadFile

from app.api.knowledge_base import search_knowledge_bases, upload_knowledge_base
from app.errors import TranslationError
from app.schemas.knowledge_base import KnowledgeSearchRequest
from app.schemas.rag import RAGSearchResult
from app.services.knowledge_base_service import (
    KnowledgeBaseRegistry,
    chunks_to_corpus_entries,
)
from app.utils.knowledge_parser import KnowledgeChunk, parse_and_chunk_knowledge


def test_markdown_and_csv_knowledge_documents_are_semantically_chunked():
    markdown = (
        "# 世界观\n\n燕云地区长期处于战乱。" * 30
        + "\n\n## 角色\n\n无名客必须保持冷静克制的语气。" * 20
    ).encode()
    md_chunks = parse_and_chunk_knowledge(
        markdown,
        "world.md",
        chunk_size=240,
        chunk_overlap=40,
    )
    csv_chunks = parse_and_chunk_knowledge(
        "term,rule\n无名客,角色名不可意译\n踏雪,技能名保持统一\n".encode(),
        "rules.csv",
        chunk_size=240,
    )

    assert len(md_chunks) > 2
    assert {item.title for item in md_chunks} >= {"世界观", "角色"}
    assert [item.row for item in csv_chunks] == [1, 2]
    assert "角色名不可意译" in csv_chunks[0].text


def test_pdf_knowledge_document_extracts_page_text():
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 72 720 Td (Localization knowledge base PDF) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(content)
    stream = BytesIO()
    writer.write(stream)

    chunks = parse_and_chunk_knowledge(stream.getvalue(), "guide.pdf")

    assert chunks[0].text == "Localization knowledge base PDF"
    assert chunks[0].page == 1


def test_knowledge_registry_keeps_two_fixed_indexes_and_idempotent_files(tmp_path):
    registry = KnowledgeBaseRegistry(
        tmp_path / "knowledge.json",
        game_collection="game_collection",
        l10n_collection="l10n_collection",
    )
    record = registry.prepare_file(
        kb_type="game",
        filename="world.md",
        content_type="text/markdown",
        raw=b"world",
        chunks=1,
        source_lang="zh",
        target_lang="ja",
    )

    assert registry.save_file(record) is False
    assert registry.save_file(record) is True
    assert registry.get("game").collection == "game_collection"
    assert registry.get("l10n").collection == "l10n_collection"
    assert len(registry.get("game").files) == 1

    entries = chunks_to_corpus_entries(
        [KnowledgeChunk(text="世界观正文", title="世界观")],
        file=record,
    )
    assert entries[0].metadata["kb_scope"] == "game_kb"
    assert entries[0].metadata["source_lang"] == "zh"
    assert entries[0].metadata["target_lang"] == "ja"
    assert entries[0].idempotency_key.endswith(":0")


@pytest.mark.asyncio
async def test_kb_upload_endpoint_parses_indexes_and_records_file(
    tmp_path, monkeypatch
):
    registry = KnowledgeBaseRegistry(
        tmp_path / "knowledge.json",
        game_collection="game_collection",
        l10n_collection="l10n_collection",
    )
    indexed = []

    class RAG:
        async def index(self, entries, *, collection, wait):
            indexed.extend(entries)
            assert collection == "game_collection"
            assert wait is True
            return len(entries)

        async def list_collections(self):
            return [
                {
                    "name": "game_collection",
                    "points_count": len(indexed),
                    "status": "green",
                    "compatible": True,
                }
            ]

    monkeypatch.setattr(
        "app.api.knowledge_base.get_knowledge_base_registry",
        lambda: registry,
    )
    raw = "# 世界观\n\n无名客来自燕云。".encode()
    upload = UploadFile(
        BytesIO(raw),
        filename="world.md",
        headers=Headers({"content-type": "text/markdown"}),
    )
    response = await upload_knowledge_base(
        kb_type=None,
        type_="game",
        source_lang="zh",
        target_lang="ja",
        file=upload,
        svc=RAG(),
        settings=SimpleNamespace(
            upload_max_bytes=1024 * 1024,
            kb_chunk_size=1000,
            kb_chunk_overlap=120,
            kb_max_extracted_chars=100_000,
            kb_max_chunks=100,
        ),
    )

    assert response.indexed == 1
    assert response.kb.kb_id == "game_kb"
    assert response.file.source_lang == "zh"
    assert indexed[0].metadata["filename"] == "world.md"

    duplicate = await upload_knowledge_base(
        kb_type="game",
        type_=None,
        source_lang="zh",
        target_lang="en",
        file=UploadFile(
            BytesIO(raw),
            filename="renamed.md",
            headers=Headers({"content-type": "text/markdown"}),
        ),
        svc=RAG(),
        settings=SimpleNamespace(
            upload_max_bytes=1024 * 1024,
            kb_chunk_size=1000,
            kb_chunk_overlap=120,
            kb_max_extracted_chars=100_000,
            kb_max_chunks=100,
        ),
    )

    assert duplicate.deduplicated is True
    assert duplicate.file.filename == "world.md"
    assert duplicate.file.target_lang == "ja"
    assert len(registry.get("game").files) == 1


@pytest.mark.asyncio
async def test_multi_source_search_groups_results_and_isolates_source_failure(
    monkeypatch,
):
    filters_by_collection = {}

    class Registry:
        def get(self, kb_type):
            return SimpleNamespace(
                collection=f"{kb_type}_collection",
                chunks=1,
            )

    class Projects:
        def profile(self, project_id):
            assert project_id == "project/demo"
            return SimpleNamespace(
                source_lang="zh",
                target_lang="ja",
                target_langs=("ja",),
                qdrant_collection="project_collection",
            )

    class RAG:
        async def search(self, query, *, collection, **kwargs):
            filters_by_collection[collection] = kwargs
            if collection == "l10n_collection":
                raise TranslationError("synthetic failure")
            return [
                RAGSearchResult(
                    source=f"{collection}:{query}",
                    target="evidence",
                    score=0.9,
                    similarity=0.8,
                )
            ]

    monkeypatch.setattr(
        "app.api.knowledge_base.get_knowledge_base_registry",
        lambda: Registry(),
    )
    response = await search_knowledge_bases(
        KnowledgeSearchRequest(
            query="无名客",
            kb_scopes=["project_rag", "game_kb", "l10n_kb"],
            kb_priorities={"project_rag": 3, "game_kb": 2, "l10n_kb": 1},
            project_id="project/demo",
            source_lang="zh",
            target_lang="ja",
        ),
        svc=RAG(),
        projects=Projects(),
    )

    assert response.total == 2
    assert response.kb_priorities == {
        "project_rag": 3,
        "game_kb": 2,
        "l10n_kb": 1,
    }
    assert [source.scope for source in response.sources] == [
        "l10n_kb",
        "game_kb",
        "project_rag",
    ]
    assert list(response.results_by_scope) == [
        "l10n_kb",
        "game_kb",
        "project_rag",
    ]
    assert response.results_by_scope["project_rag"][0].source.startswith(
        "project_collection"
    )
    assert response.results_by_scope["game_kb"][0].source.startswith("game_collection")
    assert response.results_by_scope["l10n_kb"] == []
    assert response.failures["l10n_kb"].code == "rag_source_failed"
    assert filters_by_collection["project_collection"]["source_lang"] == "zh"
    assert filters_by_collection["project_collection"]["target_lang"] == "ja"
    assert "source_lang" not in filters_by_collection["game_collection"]
    assert "target_lang" not in filters_by_collection["l10n_collection"]
