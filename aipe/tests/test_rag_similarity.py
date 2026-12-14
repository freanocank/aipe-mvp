from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.errors import TranslationError
from app.schemas.rag import CorpusEntry
from app.services.rag_service import RAGService, _cosine_similarity


def test_cosine_similarity_is_clamped_and_missing_safe():
    assert _cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert _cosine_similarity([1.0], [-1.0]) == 0.0
    assert _cosine_similarity([], []) is None
    assert _cosine_similarity([1.0], [1.0, 0.0]) is None


@pytest.mark.asyncio
async def test_hybrid_search_returns_dense_similarity_without_changing_rrf_order():
    settings = SimpleNamespace(
        qdrant_collection="test",
        rag_threshold=0.5,
        rag_top_k=3,
        rag_dense_prefetch=20,
        rag_sparse_prefetch=20,
        rag_ingest_batch_size=64,
        rag_ingest_concurrency=6,
    )
    llm = SimpleNamespace(embed=AsyncMock(return_value=[1.0, 0.0]))
    service = RAGService(settings, llm)
    service._ensure_collection = AsyncMock()
    service._read_collection_size = AsyncMock(return_value=2)
    client = SimpleNamespace(
        query_points=AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        payload={"source": "lower rrf", "target": "Dense match"},
                        score=0.03,
                        vector={"dense": [1.0, 0.0]},
                    ),
                    SimpleNamespace(
                        payload={"source": "higher rrf", "target": "Sparse match"},
                        score=0.04,
                        vector={"dense": [0.0, 1.0]},
                    ),
                    SimpleNamespace(
                        payload={"source": "missing vector", "target": "Legacy candidate"},
                        score=0.02,
                        vector=None,
                    ),
                ]
            )
        )
    )
    service._client_instance = client
    service._client_loop = asyncio.get_running_loop()

    results = await service.search("query", threshold=0.0, top_k=3)

    assert [result.source for result in results] == [
        "higher rrf",
        "lower rrf",
        "missing vector",
    ]
    assert [result.score for result in results] == [0.04, 0.03, 0.02]
    assert [result.similarity for result in results] == [0.0, 1.0, None]
    assert client.query_points.await_args.kwargs["with_vectors"] == ["dense"]


def _ingest_service(settings: SimpleNamespace, llm) -> tuple[RAGService, SimpleNamespace]:
    service = RAGService(settings, llm)
    service._ensure_collection = AsyncMock()
    client = SimpleNamespace(upsert=AsyncMock())
    service._client_instance = client
    service._client_loop = asyncio.get_running_loop()
    return service, client


def _ingest_settings(**overrides) -> SimpleNamespace:
    values = {
        "qdrant_collection": "test",
        "rag_threshold": 0.5,
        "rag_top_k": 3,
        "rag_dense_prefetch": 20,
        "rag_sparse_prefetch": 20,
        "rag_ingest_batch_size": 2,
        "rag_ingest_concurrency": 3,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.asyncio
async def test_rag_index_embeds_batches_concurrently_without_losing_rows():
    """入库必须并发调用 embedding，否则大语料会跑成几十分钟并触发上层超时。"""
    in_flight = 0
    max_in_flight = 0

    class FakeLLM:
        async def embed_batch(self, texts):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return [[1.0, 0.0] for _ in texts]

    service, client = _ingest_service(_ingest_settings(), FakeLLM())
    entries = [CorpusEntry(source=f"src-{i}", target=f"tgt-{i}") for i in range(12)]

    done = await service.index(entries, source_lang="zh", target_lang="en")

    assert done == 12
    assert client.upsert.await_count == 6  # 12 行 / 每批 2 行
    assert max_in_flight > 1  # 真正并发，而不是串行
    assert max_in_flight <= 3  # 但仍然受 rag_ingest_concurrency 约束
    indexed = [
        point.payload["source"]
        for call in client.upsert.await_args_list
        for point in call.kwargs["points"]
    ]
    assert sorted(indexed) == sorted(entry.source for entry in entries)


@pytest.mark.asyncio
async def test_rag_index_stops_other_batches_when_embedding_fails():
    class FailingLLM:
        def __init__(self) -> None:
            self.calls = 0

        async def embed_batch(self, texts):
            self.calls += 1
            if "src-0" in texts:
                raise RuntimeError("gateway down")
            await asyncio.sleep(0.05)
            return [[1.0, 0.0] for _ in texts]

    llm = FailingLLM()
    service, client = _ingest_service(_ingest_settings(), llm)
    entries = [CorpusEntry(source=f"src-{i}", target=f"tgt-{i}") for i in range(12)]

    with pytest.raises(TranslationError) as raised:
        await service.index(entries)

    assert "[ERROR: AI_FAIL] embed_batch" in str(raised.value)
    # 失败后立即取消其余批次，而不是把 6 个批次全部跑完（实际在飞的是并发窗口内的几个）
    assert llm.calls < 6
    assert client.upsert.await_count < 6
