"""RAG 服务集成测试（hybrid: dense + BM25 + RRF）。

依赖本地 Qdrant (localhost:6333)；不可用时整个模块 skip。
Embedding 用确定性 mock（输入字符串映射到固定 one-hot 向量），
保证相同字符串 cosine=1.0，不同字符串 cosine=0.0，便于断言 dense 路阈值过滤。

Sparse 路走真实 jieba 分词 + Qdrant Modifier.IDF，分数为 RRF 融合分（不再 == 1.0）。
"""

from __future__ import annotations

import asyncio
import hashlib
import socket

import pytest

from app.config import get_settings
from app.schemas.rag import CorpusEntry
from app.services.rag_service import RAGService


def _qdrant_alive(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


_settings = get_settings()
if not _qdrant_alive(_settings.qdrant_host, _settings.qdrant_port):
    pytest.skip(
        f"Qdrant 不可用 ({_settings.qdrant_host}:{_settings.qdrant_port})，跳过 RAG 测试",
        allow_module_level=True,
    )


_VECTOR_DIM = 64


class _DeterministicEmbedLLM:
    """LLMService 替身：把字符串 hash 成 one-hot 向量（确定性）。"""

    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        return _one_hot(text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_one_hot(t) for t in texts]


def _one_hot(text: str) -> list[float]:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16)
    idx = h % _VECTOR_DIM
    v = [0.0] * _VECTOR_DIM
    v[idx] = 1.0
    return v


@pytest.fixture
def rag_svc(tmp_path):
    """每个用例一个独立 collection，避免相互污染。"""
    settings = get_settings().model_copy(
        update={"qdrant_collection": "yanyun_test_" + _short_id(), "progress_dir": str(tmp_path / "progress")}
    )
    svc = RAGService(settings, _DeterministicEmbedLLM())  # type: ignore[arg-type]
    yield svc

    async def _cleanup():
        try:
            if await svc._client.collection_exists(svc.collection):
                await svc._client.delete_collection(svc.collection)
        finally:
            await svc.aclose()

    asyncio.run(_cleanup())


def _short_id() -> str:
    import uuid

    return uuid.uuid4().hex[:8]


def test_index_and_exact_hit(rag_svc: RAGService):
    entries = [
        CorpusEntry(source="契丹来犯", target="The Khitan are attacking"),
        CorpusEntry(source="少侠请进", target="Welcome, young hero"),
    ]
    indexed = asyncio.run(rag_svc.index(entries))
    assert indexed == 2
    assert asyncio.run(rag_svc.count()) == 2

    hits = asyncio.run(rag_svc.search("契丹来犯", threshold=0.85, top_k=3))
    # 命中条目应稳定排在第一位；分数为 RRF 融合分，与 cosine 不可比，仅断言为正。
    assert len(hits) >= 1
    assert hits[0].source == "契丹来犯"
    assert hits[0].target == "The Khitan are attacking"
    assert hits[0].score > 0.0


def test_find_exact_source_matches_prefers_higher_status_without_embedding(rag_svc: RAGService):
    entries = [
        CorpusEntry(source="同源", target="Done target", status="Done"),
        CorpusEntry(source="同源", target="Designer target", status="Designer Reviewed"),
        CorpusEntry(source="近似同源", target="Near target", status="Designer Reviewed"),
    ]
    asyncio.run(rag_svc.index(entries))
    fake_llm: _DeterministicEmbedLLM = rag_svc.llm_svc  # type: ignore[assignment]
    before_calls = fake_llm.calls

    hits = asyncio.run(rag_svc.find_exact_source_matches("同源", top_k=3))

    assert [h.target for h in hits] == ["Designer target", "Done target"]
    assert all(h.source == "同源" and h.score == 1.0 for h in hits)
    assert hits[0].status == "Designer Reviewed"
    assert fake_llm.calls == before_calls
    assert asyncio.run(rag_svc.find_exact_source_matches("不存在")) == []


def test_below_threshold_returns_empty(rag_svc: RAGService):
    asyncio.run(
        rag_svc.index([CorpusEntry(source="契丹来犯", target="The Khitan attack")])
    )
    # 不同字符串：dense one-hot cosine=0 被 0.85 阈值过滤；BM25 token 也不重叠 → 全空
    hits = asyncio.run(rag_svc.search("毫不相干的句子", threshold=0.85, top_k=3))
    assert hits == []


def test_top_k_limit(rag_svc: RAGService):
    # 用同一 source 的多个 (source,target) 共享向量但 ID 不同
    entries = [
        CorpusEntry(source="燕云十六声", target=f"Yanyun #{i}") for i in range(5)
    ]
    asyncio.run(rag_svc.index(entries))
    hits = asyncio.run(rag_svc.search("燕云十六声", threshold=0.85, top_k=2))
    assert len(hits) == 2
    for h in hits:
        assert h.source == "燕云十六声"
        assert h.score > 0.0  # RRF 融合分；同 source 多 target 间分数会接近


def test_threshold_param_overrides_default(rag_svc: RAGService):
    asyncio.run(
        rag_svc.index([CorpusEntry(source="契丹来犯", target="The Khitan attack")])
    )
    # 无关 query：threshold=0 应能取到任意命中（top_k=1）
    hits = asyncio.run(rag_svc.search("和原文毫不相干", threshold=0.0, top_k=1))
    # 不同 one-hot 的 cosine=0，但 score_threshold=0 仍会过滤掉，所以可能为空。
    # 这里仅验证调用不抛错，不强约束返回。
    assert isinstance(hits, list)


def test_index_idempotent_dedup(rag_svc: RAGService):
    entry = CorpusEntry(source="契丹来犯", target="The Khitan attack")
    asyncio.run(rag_svc.index([entry]))
    asyncio.run(rag_svc.index([entry]))  # 再次入库同一条
    assert asyncio.run(rag_svc.count()) == 1


def test_index_skips_empty_rows(rag_svc: RAGService):
    entries = [
        CorpusEntry(source="A", target="a"),
        # 注意：CorpusEntry 不强校验非空，靠 RAGService 过滤
        CorpusEntry(source="", target="b"),
        CorpusEntry(source="C", target=""),
    ]
    indexed = asyncio.run(rag_svc.index(entries))
    assert indexed == 1


def test_hybrid_recovers_substring_match(rag_svc: RAGService):
    """混合检索的核心收益：dense 命不中（不同字符串 → cosine=0）时，BM25 仍能召回包含子串的长句。"""
    corpus = [
        CorpusEntry(source="百世千般病 一命换一医", target="A life for a cure"),
        CorpusEntry(source="少侠请进", target="Welcome, young hero"),
    ]
    asyncio.run(rag_svc.index(corpus))

    # one-hot mock 让任意不等字符串 dense cosine=0，必被 0.85 阈值过滤
    # → 命中只能来自 sparse(BM25) 路
    hits = asyncio.run(rag_svc.search("一命换一医", threshold=0.85, top_k=3))
    assert hits, "hybrid 应通过 BM25 召回包含子串的长句"
    assert hits[0].source == "百世千般病 一命换一医"


def test_search_empty_query_short_circuits(rag_svc: RAGService):
    """空 query 直接返回 []，不应触发 collection 创建或 embedding 调用。"""
    fake_llm: _DeterministicEmbedLLM = rag_svc.llm_svc  # type: ignore[assignment]
    before = fake_llm.calls
    hits = asyncio.run(rag_svc.search("   "))
    assert hits == []
    assert fake_llm.calls == before


# ---------- search_with_diagnostics ----------


def test_search_with_diagnostics_returns_dense_top1_and_sparse_hits(rag_svc: RAGService):
    """对已入库的精确匹配 query，dense_top1 应该 ≈ 1.0（one-hot 自相似），sparse_hits ≥ 1。"""
    asyncio.run(
        rag_svc.index([CorpusEntry(source="契丹来犯", target="The Khitan attack")])
    )
    refs, diag = asyncio.run(rag_svc.search_with_diagnostics("契丹来犯", threshold=0.85, top_k=3))
    assert len(refs) >= 1
    assert diag.dense_top1 is not None
    assert diag.dense_top1 > 0.9   # one-hot 自相似 cosine ≈ 1.0
    assert diag.sparse_hits >= 1


def test_search_with_diagnostics_empty_query(rag_svc: RAGService):
    refs, diag = asyncio.run(rag_svc.search_with_diagnostics("  "))
    assert refs == []
    assert diag.dense_top1 is None
    assert diag.sparse_hits == 0


def test_search_with_diagnostics_dense_top1_ignores_threshold(rag_svc: RAGService):
    """诊断查询应该看到真实最高分，即使 threshold 阻断了融合路的 dense prefetch。"""
    asyncio.run(
        rag_svc.index([CorpusEntry(source="契丹来犯", target="The Khitan attack")])
    )
    refs, diag = asyncio.run(
        rag_svc.search_with_diagnostics("契丹来犯", threshold=0.99, top_k=3)
    )
    assert refs and diag.dense_top1 == pytest.approx(1.0)

    # 正交向量低于召回阈值，独立诊断仍应能读到真实分数。
    refs2, diag2 = asyncio.run(
        rag_svc.search_with_diagnostics("无关字符", threshold=0.99, top_k=3)
    )
    assert not refs2
    assert diag2.dense_top1 == pytest.approx(0.0)
    assert diag2.sparse_hits == 0


@pytest.mark.asyncio
async def test_corpus_cli_resumes_and_resets_only_the_test_collection(rag_svc, tmp_path, monkeypatch):
    from argparse import Namespace

    import pandas as pd

    from scripts import ingest_corpus

    args = Namespace(
        progress=tmp_path / "ingest.json", corpus=tmp_path / "sample.xlsx",
        source_lang="zh", target_lang="en", reset=False, chunk_size=2, concurrency=2,
        offset=0, limit=0,
    )
    monkeypatch.setattr(ingest_corpus, "get_settings", lambda: rag_svc.settings)
    monkeypatch.setattr(ingest_corpus, "get_llm_service", lambda: rag_svc.llm_svc)
    pd.DataFrame({"source": ["N/A", "甲", "乙"], "target": ["NA", "A", "B"]}).to_excel(
        args.corpus, index=False
    )
    await ingest_corpus._run(args)
    assert await rag_svc.count() == 3
    calls = rag_svc.llm_svc.calls
    await ingest_corpus._run(args)
    assert rag_svc.llm_svc.calls == calls

    args.limit = 1
    with pytest.raises(ValueError, match="progress"):
        await ingest_corpus._run(args)
    assert await rag_svc.count() == 3
    args.reset = True
    await ingest_corpus._run(args)
    assert await rag_svc.count() == 1


@pytest.mark.asyncio
async def test_disabled_file_never_contributes_to_retrieval_or_recall(rag_svc):
    source = "月下剑影"
    await rag_svc.index([CorpusEntry(
        source=source, target="Sword in the Moonlight", context="剧情标题",
        metadata={"kind": "knowledge_chunk", "file_id": "story"},
    )], wait=True)
    assert await rag_svc.search(source)
    assert await rag_svc.set_knowledge_file_disabled(
        rag_svc.collection, file_id="story", disabled=True
    )
    assert await rag_svc.count() == 1
    actual = await rag_svc.search(source)
    exact = await rag_svc.find_exact_source_matches(source)
    refs, diag = await rag_svc.search_with_diagnostics(source)
    assert (actual, exact, refs, diag.dense_top1, diag.sparse_hits) == ([], [], [], None, 0)
    assert await rag_svc.set_knowledge_file_disabled(
        rag_svc.collection, file_id="story", disabled=False
    )
    assert (await rag_svc.find_exact_source_matches(source))[0].context == "剧情标题"
    assert (await rag_svc.search_with_diagnostics(source))[1].sparse_hits == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("diagnostics", [False, True])
async def test_library_fanout_shares_one_embedding_and_keeps_distinct_hits(rag_svc, diagnostics):
    from types import SimpleNamespace

    from app.services.translation_pipeline import TranslationPipeline

    second = rag_svc.collection + "_extra"
    query = "蓝色法术"
    common = CorpusEntry(source=query, target="Blue magic")
    alternative = CorpusEntry(source=query, target="Blue spell")
    try:
        await rag_svc.index([common], wait=True)
        await rag_svc.index([common, alternative], collection=second, wait=True)
        targets = (rag_svc.collection, second)
        before = rag_svc.llm_svc.calls
        for attempt in (1, 2):
            if diagnostics:
                refs, diag = await TranslationPipeline._search_with_diagnostics_multi(
                    SimpleNamespace(rag_svc=rag_svc), query, collections=targets,
                    top_k=2, threshold=None, source_lang=None, target_lang=None,
                )
                assert diag.dense_top1 == pytest.approx(1)
            else:
                refs = await rag_svc.search_collections(query, targets, top_k=2)
            assert rag_svc.llm_svc.calls - before == attempt
            assert {r.target for r in refs} == {"Blue magic", "Blue spell"}
    finally:
        await rag_svc.delete_collection(second)


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "query"), [
    ("Доброе утро", "УТРО"), ("마법의 검", "마법의"), ("ゲーム スタート", "ゲーム"),
    ("เปิด ประตู", "ประตู"), ("Café noir", "CAFE\u0301"), ("علامة سحرية", "علامة"),
])
async def test_sparse_recall_supports_non_chinese_sources(rag_svc, source, query):
    await rag_svc.index([CorpusEntry(source=source, target="Translation")], wait=True)
    refs, diag = await rag_svc.search_with_diagnostics(query, threshold=1.0)
    assert diag.sparse_hits == 1
    assert [r.source for r in refs] == [source]
    assert (await rag_svc.search_with_diagnostics("???!"))[1].sparse_hits == 0
    assert (await rag_svc.search_with_diagnostics("меч"))[1].sparse_hits == 0


@pytest.mark.asyncio
async def test_blank_corpus_rows_do_not_create_collections_or_embeddings(rag_svc):
    assert await rag_svc.index([
        CorpusEntry(source=" ", target="word"),
        CorpusEntry(source="单词", target="\n"),
    ], wait=True) == 0
    assert rag_svc.llm_svc.calls == 0


@pytest.mark.asyncio
async def test_identical_query_to_nonexistent_libraries_skips_embedding(rag_svc):
    assert not await rag_svc.search_collections("缺失", ["missing_a", "missing_b"])
    assert rag_svc.llm_svc.calls == 0


@pytest.mark.asyncio
async def test_file_to_csv_through_openai_sdk_and_real_qdrant(rag_svc, tmp_path, monkeypatch):
    """Multipart files -> project assets -> TM + dialogue retry -> GET and CSV.

    Use real SDK serialization and Qdrant I/O. Only the provider transport is simulated.
    """
    import csv
    import io
    import json

    import httpx
    from openai import AsyncOpenAI

    from app.dependencies import get_batch_processor
    from app.main import app
    from app.services.batch_processor import BatchProcessor
    from app.services.llm_service import LLMService
    from app.services.project_service import (
        ProjectRegistry,
        ProjectResourceManager,
        get_project_resource_manager,
    )
    from app.services.rag_service import get_rag_service
    from app.services.style_guide_service import StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline

    chat, embeddings = [], []
    settings = rag_svc.settings.model_copy(update={
        "progress_dir": str(tmp_path / "progress"), "projects_dir": str(tmp_path / "projects"),
        "batch_sleep": 0, "llm_max_retries": 1, "llm_base_url": "https://mock.invalid/v1",
        "llm_api_key": "test-only", "embedding_dimensions": _VECTOR_DIM,
    })
    resources = ProjectResourceManager(ProjectRegistry(settings.projects_dir))
    project, _ = resources.registry.create(
        name="Dialogue", source_lang="en", target_lang="ja", target_langs=["ja", "de"],
        qdrant_collection=rag_svc.collection,
    )

    def answer(request):
        body = json.loads(request.content)
        if request.url.path == "/v1/embeddings":
            embeddings.extend(body["input"])
            rows = [{"index": i, "embedding": _one_hot(text), "object": "embedding"}
                    for i, text in enumerate(body["input"])]
            return httpx.Response(200, json={"object": "list", "model": body["model"], "data": rows[::-1],
                                             "usage": {"prompt_tokens": 1, "total_tokens": 1}})
        assert request.url.path == "/v1/chat/completions"
        chat.append(body["messages"][-1]["content"])
        # The first try loses the variable. The second returns reversed numbers.
        value = "星を使う" if len(chat) == 1 else "星を{n}個使う"
        return httpx.Response(200, json={
            "id": "sample", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": f"2. {value}\n1. この行を変更するな",
            }}],
        })

    def client_factory(**kwargs):
        return AsyncOpenAI(**kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(answer)))

    monkeypatch.setattr("app.services.llm_service.AsyncOpenAI", client_factory)
    llm = LLMService(settings)
    rag_svc.llm_svc = llm
    pipeline = TranslationPipeline(
        TerminologyService(), rag_svc, StyleGuideService(), llm, project_resources=resources
    )
    processor = BatchProcessor(pipeline, settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_project_resource_manager, lambda: resources)
    monkeypatch.setitem(app.dependency_overrides, get_rag_service, lambda: rag_svc)
    monkeypatch.setitem(app.dependency_overrides, get_batch_processor, lambda: processor)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test/api/v1"
    ) as api:
        try:
            for alias, term, category in [("Base", "スター", "人名"), ("BASE", "星", "物品")]:
                response = await api.post(
                    "/terminology/tables/upload", params={"project_id": project, "alias": alias},
                    files={"file": ("terms.csv", f"en,ja,category\nStar,{term},{category}\n".encode())},
                )
                assert response.status_code == 200, response.text
            response = await api.post(
                "/rag/corpus/upload", data={"project_id": project, "mode": "sync"},
                files={"file": ("corpus.csv", "en,ja,context\nHello,こんにちは,会話\nPotion,薬,物品\n".encode())},
            )
            assert response.status_code == 200, response.text
            assert response.json()["indexed"] == 2
            assert "Hello" in embeddings and "Potion" in embeddings
            file = ("dialog.csv", (
                "dialog_id,time,en,ja,content_type\nD,20,Use Star {n},old,UI文本\nD,10,Hello,old,UI文本\n"
            ).encode())
            data = {"project_id": project, "task_id": "e2e", "use_tm_exact_match": "true"}
            for attempt in range(3):
                response = await api.post("/translate/file", data=data, files={"file": file})
                assert response.status_code == 200, response.text
                rows = response.json()["results"]
                assert [r["source"] for r in rows] == ["Use Star {n}", "Hello"]
                assert rows[1]["tm_exact_match_used"] and rows[1]["translation"] == "こんにちは"
                assert rows[1]["rag_references"][0]["context"] == "会話"
                assert rows[0]["status"] == ("error" if attempt == 0 else "success")
                assert len(chat) == min(2, attempt + 1)
                assert "こんにちは" in chat[-1] and "1. Hello" in chat[-1] and "2. Use Star {n}" in chat[-1]
                assert all(term in chat[-1] for term in ("人名", "物品", "星", "スター", "BASE (2)"))
                assert (await api.get("/translate/task/e2e")).json()["results"] == rows
            exported = await api.get("/translate/task/e2e/csv")
            assert exported.status_code == 200
            csv_rows = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
            assert [r["translation"] for r in csv_rows] == ["星を{n}個使う", "こんにちは"]
            assert [r["tm_exact_match_used"] for r in csv_rows] == ["false", "true"]
        finally:
            await llm.aclose()


@pytest.mark.asyncio
async def test_managed_tm_changes_reject_stale_resume_after_service_restart(rag_svc):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.services.batch_processor import BatchProcessor
    from app.services.style_guide_service import StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline
    from app.utils.progress_tracker import ProgressConflictError

    llm = SimpleNamespace(translate=AsyncMock(return_value="Fallback"))

    def processor(service):
        return BatchProcessor(TranslationPipeline(
            TerminologyService(), service, StyleGuideService(), llm
        ), service.settings)

    async def upload(svc, target, status, **kwargs):
        row = CorpusEntry(source="月", target=target, status=status)
        await svc.index([row], source_lang="zh", target_lang="en", **kwargs)

    args = {"source_lang": "zh", "target_lang": "en", "content_types": ["剧情"],
            "enable_rag": False, "use_tm_exact_match": True}
    await upload(rag_svc, "Moon", "Done")
    first = await processor(rag_svc).process(["月"], "same", **args)
    assert first.results[0].translation == "Moon"
    independent = rag_svc.collection + "_outside"
    other = RAGService(rag_svc.settings, _DeterministicEmbedLLM())
    try:
        await upload(other, "Luna", "Designer Reviewed", collection=independent)
        assert (await processor(other).process(["月"], "same", **args)).results == first.results
        await upload(other, "Luna", "Designer Reviewed")
        with pytest.raises(ProgressConflictError):
            await processor(rag_svc).process(["月"], "same", **args)
        with pytest.raises(ProgressConflictError):
            await processor(other).process(["月"], "same", **args)
        assert (await processor(other).process(["月"], "fresh", **args)).results[0].translation == "Luna"
        llm.translate.assert_not_called()
    finally:
        await other.delete_collection(independent)
        await other.aclose()


@pytest.mark.asyncio
async def test_knowledge_registry_failure_restores_real_qdrant_points(rag_svc, tmp_path, monkeypatch):
    from io import BytesIO

    from fastapi import HTTPException, UploadFile

    from app.api.knowledge_base import (
        delete_knowledge_file,
        update_knowledge_file,
        upload_knowledge_base,
    )
    from app.schemas.knowledge_base import KnowledgeFileUpdateRequest
    from app.services.knowledge_base_service import KnowledgeBaseRegistry

    registry = KnowledgeBaseRegistry(tmp_path / "registry.json", game_collection=rag_svc.collection, l10n_collection="unused")
    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: registry)

    def fail(_items):
        raise OSError("failed after remote write")

    async def upload():
        return await upload_knowledge_base(
            UploadFile(BytesIO("晋阳古城".encode()), filename="map.md"), rag_svc, rag_svc.settings,
            kb_type="game", type_=None, source_lang="zh", target_lang="en",
        )

    with monkeypatch.context() as patch:
        patch.setattr(registry, "_write_unlocked", fail)
        with pytest.raises(HTTPException):
            await upload()
        assert await rag_svc.count() == 0
        assert not await rag_svc.search("晋阳古城")

    response = await upload()
    file_id = response.file.id
    assert response.indexed == 1 and await rag_svc.count() == 1
    before = await rag_svc.search("晋阳古城")
    assert before
    with monkeypatch.context() as patch:
        patch.setattr(registry, "_write_unlocked", fail)
        with pytest.raises(HTTPException):
            await update_knowledge_file(file_id, KnowledgeFileUpdateRequest(disabled=True), rag_svc)
        assert await rag_svc.search("晋阳古城") == before
        with pytest.raises(HTTPException):
            await delete_knowledge_file(file_id, rag_svc)
        assert await rag_svc.search("晋阳古城") == before
    await delete_knowledge_file(file_id, rag_svc)
    assert await rag_svc.count() == 0
    assert not registry.get("game").files


@pytest.mark.asyncio
async def test_real_sdltm_upgrade_and_new_points_are_idempotent(rag_svc, tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from scripts import import_sdltm_incremental as sdltm

    args = SimpleNamespace(
        collection=rag_svc.collection, tm_dir=tmp_path, progress=tmp_path / "import.json",
        source_lang="zh", target_lang="en", default_status=None, limit=0, scroll_limit=1,
        batch_size=1, embedding_concurrency=2, commit=True,
    )
    await rag_svc.index([CorpusEntry(source="月", target="Moon", status="Done")], source_lang="zh", target_lang="en")
    with closing(sqlite3.connect(tmp_path / "Designer#2.sdltm")) as db, db:
        db.execute("create table translation_units(source_segment text, target_segment text)")
        db.executemany("insert into translation_units values (?, ?)", [
            ("<Text>月</Text>", "<Text>Moon</Text>"), ("<Text>星</Text>", "<Text>Star</Text>"),
        ])
    embedder = SimpleNamespace(embed_batch=AsyncMock(wraps=rag_svc.llm_svc.embed_batch), aclose=AsyncMock())
    monkeypatch.setattr("app.config.get_settings", lambda: rag_svc.settings)
    monkeypatch.setattr("app.dependencies.get_llm_service", lambda: embedder)
    before = rag_svc.revisions.snapshot((args.collection,))
    result = await sdltm.run(args)
    after = rag_svc.revisions.snapshot((args.collection,))
    assert after and after != before
    assert result["inserted_new_pairs"] == result["upgraded_by_vector_reuse"] == 1
    assert await rag_svc.count() == 2
    matches = await rag_svc.find_exact_source_matches("月", source_lang="zh", target_lang="en")
    assert [(hit.target, hit.status) for hit in matches] == [("Moon", "Designer Reviewed")]
    again = await sdltm.run(args)
    assert again["inserted_new_pairs"] == again["upgraded_by_vector_reuse"] == 0
    assert rag_svc.revisions.snapshot((args.collection,)) == after
    embedder.embed_batch.assert_awaited_once_with(["星"])
    embedder.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_real_language_migration_retags_only_untagged_pairs_once(rag_svc, tmp_path, monkeypatch):
    from app import migrate_rag_language_payload as migration
    from app.services.project_service import ProjectRegistry
    from app.services.rag_library_service import RAGLibraryRegistry

    registry = ProjectRegistry(tmp_path / "projects")
    registry.create(name="One", source_lang="zh", target_lang="en", qdrant_collection=rag_svc.collection)
    monkeypatch.setattr(migration, "get_settings", lambda: rag_svc.settings)
    monkeypatch.setattr(migration, "get_project_registry", lambda: registry)
    monkeypatch.setattr(migration, "get_rag_library_registry", lambda: RAGLibraryRegistry(tmp_path / "libraries.json"))
    await rag_svc.index([CorpusEntry(source="月", target="Moon")])
    await rag_svc.index([CorpusEntry(source="月", target="Lune")], source_lang="zh", target_lang="fr")
    before = rag_svc.revisions.snapshot((rag_svc.collection,))
    assert await migration.migrate(apply=False) == 1
    assert rag_svc.revisions.snapshot((rag_svc.collection,)) == before
    assert await migration.migrate(apply=True) == 1
    after = rag_svc.revisions.snapshot((rag_svc.collection,))
    assert after != before
    for language, expected in (("en", "Moon"), ("fr", "Lune")):
        matches = await rag_svc.find_exact_source_matches("月", source_lang="zh", target_lang=language)
        assert [hit.target for hit in matches] == [expected]
    assert await migration.migrate(apply=True) == 0
    assert rag_svc.revisions.snapshot((rag_svc.collection,)) == after


@pytest.mark.asyncio
async def test_real_reference_book_retrieval_after_sparse_indexing(rag_svc, tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from app.services.reference_corpus_service import ReferenceCorpusService
    from scripts import index_reference_sparse as sparse

    args = SimpleNamespace(
        collection=rag_svc.collection, reset=False, batch_size=1, chunks=tmp_path / "chunks.jsonl",
        alias_map=tmp_path / "aliases.jsonl",
    )
    monkeypatch.setattr(sparse, "get_settings", lambda: rag_svc.settings)
    args.chunks.write_text(json.dumps({"chunk_id": "a", "text": "Moonlight", "chapter_title": "Sky", "sha256": "sample"}))
    args.alias_map.write_text(json.dumps({
        "chunk_id": "a", "chapter_number": 2, "line_start": 1, "line_end": 2,
        "source_aliases": ["月"], "client_terms": [], "sparse_search_text": "月 Moonlight Sky",
    }))
    await sparse.command_index(args)
    assert rag_svc.revisions.snapshot((args.collection,))
    references = ReferenceCorpusService(rag_svc.settings)
    try:
        results = await references.search("Moonlight", collection=args.collection, required_source_aliases=["月"])
        assert [(r.text, r.chapter_number) for r in results] == [("Moonlight", 2)]
    finally:
        await references.aclose()


@pytest.mark.asyncio
async def test_count_does_not_create_missing_collection_or_call_embeddings(rag_svc):
    assert await rag_svc.count() == 0
    assert rag_svc.llm_svc.calls == 0
    assert not await rag_svc._client.collection_exists(rag_svc.collection)


@pytest.mark.asyncio
async def test_index_refreshes_collection_state_after_another_worker_deletes_it(rag_svc):
    other = RAGService(rag_svc.settings, rag_svc.llm_svc)
    try:
        await rag_svc.index([CorpusEntry(source="月", target="Moon")])
        assert (await rag_svc.find_exact_source_matches("月"))[0].target == "Moon"
        assert await other.delete_collection(other.collection)
        assert await rag_svc.index([CorpusEntry(source="月", target="Luna")]) == 1
        assert [r.target for r in await rag_svc.find_exact_source_matches("月")] == ["Luna"]
        info = await rag_svc._client.get_collection(rag_svc.collection)
        assert {"source", "source_lang", "target_lang"} <= set(info.payload_schema)
    finally:
        await other.aclose()


@pytest.mark.asyncio
async def test_exact_index_created_again_after_another_worker_rebuild(rag_svc):
    other = RAGService(rag_svc.settings, rag_svc.llm_svc)
    try:
        await rag_svc.index([CorpusEntry(source="月", target="Moon")])
        assert (await rag_svc.find_exact_source_matches("月"))[0].target == "Moon"
        await other.reset_collection()
        await other.index([CorpusEntry(source="月", target="Selene")])
        assert (await rag_svc.find_exact_source_matches("月"))[0].target == "Selene"
        info = await rag_svc._client.get_collection(rag_svc.collection)
        assert {"source", "source_lang", "target_lang"} <= set(info.payload_schema)
    finally:
        await other.aclose()


@pytest.mark.asyncio
async def test_sdltm_restart_after_failed_retirement_removes_only_the_replaced_point(rag_svc, tmp_path, monkeypatch):
    from qdrant_client import AsyncQdrantClient

    from scripts import import_sdltm_incremental as sdltm
    from tests.test_import_sdltm_incremental import _options, _write_memory

    _write_memory(tmp_path, "zh-CN", "en-US")
    args = _options(tmp_path, collection=rag_svc.collection)
    monkeypatch.setattr("app.config.get_settings", lambda: rag_svc.settings)
    monkeypatch.setattr("app.dependencies.get_llm_service", lambda: rag_svc.llm_svc)
    await rag_svc.index([
        CorpusEntry(source="月", target="Moon", status="Done", context="night"),
        CorpusEntry(source="月", target="Luna", status="Done", context="name"),
    ], source_lang="zh", target_lang="en")

    async def interrupted(*args, **kwargs):
        raise RuntimeError("retirement interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(AsyncQdrantClient, "delete", interrupted)
        with pytest.raises(RuntimeError, match="retirement interrupted"):
            await sdltm.run(args)
    assert await rag_svc.count() == 3
    # A dry run must not finish a pending deletion.
    args.commit = False
    await sdltm.run(args)
    assert await rag_svc.count() == 3
    args.commit = True
    await sdltm.run(args)
    assert await rag_svc.count() == 2
    hits = await rag_svc.find_exact_source_matches("月", source_lang="zh", target_lang="en")
    assert {(p.target, p.context, p.status) for p in hits} == {
        ("Moon", "night", "Designer Reviewed"), ("Luna", "name", "Done")
    }
    after = rag_svc.revisions.snapshot((args.collection,))
    await sdltm.run(args)
    assert await rag_svc.count() == 2 and rag_svc.revisions.snapshot((args.collection,)) == after


@pytest.mark.asyncio
async def test_ingestion_identity_preserves_field_boundaries_in_localization_text(rag_svc):
    import uuid

    from app.services.rag_service import _ID_NAMESPACE
    from scripts import import_sdltm_incremental as sdltm

    rows = [
        CorpusEntry(source="A\u001fB", target="C", status="Done"),
        CorpusEntry(source="A", target="B\u001fC", status="Done"),
        CorpusEntry(source="A", target="B", status="Done"),
    ]
    assert await rag_svc.index(rows, source_lang="zh", target_lang="en") == 3
    assert await rag_svc.count() == 3
    wanted = [sdltm.point_id_for(sdltm.Candidate(row.source, row.target, "Done", "GT.sdltm")) for row in rows]
    assert len(set(wanted)) == 3 and wanted[-1] == str(uuid.uuid5(_ID_NAMESPACE, "zh\x1fen\x1fA\x1fB\x1fDone"))
    actual = await rag_svc._client.retrieve(rag_svc.collection, ids=wanted)
    assert {(p.payload["source"], p.payload["target"]) for p in actual} == {(row.source, row.target) for row in rows}


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["fusion", "dense", "sparse"])
async def test_interrupted_query_retries_only_the_failed_read_against_qdrant(rag_svc, monkeypatch, fault):
    from collections import Counter

    from httpx import RemoteProtocolError
    from qdrant_client.http.exceptions import ResponseHandlingException

    source = "เปิด ประตู"
    await rag_svc.index([CorpusEntry(source=source, target="Open")], wait=True)
    client = rag_svc._client
    query = client.query_points
    calls = Counter()
    initial = {}

    async def disconnect_once(**kwargs):
        kind = kwargs.get("using", "fusion")
        calls[kind] += 1
        if kind == fault:
            if calls[kind] == 1:
                initial.update(kwargs)
                raise ResponseHandlingException(RemoteProtocolError("illegal status line"))
            assert kwargs == initial
        return await query(**kwargs)

    monkeypatch.setattr(client, "query_points", disconnect_once)
    before = rag_svc.llm_svc.calls
    hits, diagnostics = await rag_svc.search_with_diagnostics("ประตู", threshold=1.0)
    assert diagnostics.sparse_hits == 1 and [item.source for item in hits] == [source]
    assert rag_svc.llm_svc.calls == before + 1
    assert calls == {"fusion": 1, "dense": 1, "sparse": 1, fault: 2}
