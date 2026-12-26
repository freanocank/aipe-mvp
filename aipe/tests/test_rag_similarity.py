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
    client = SimpleNamespace(upsert=AsyncMock(return_value=SimpleNamespace(status="completed")))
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


@pytest.mark.asyncio
async def test_import_has_bounded_tasks_and_confirms_writes_before_progress():
    start = len(asyncio.all_tasks())
    peak = 0

    async def embed(texts):
        nonlocal peak
        peak = max(peak, len(asyncio.all_tasks()) - start)
        await asyncio.sleep(0)
        return [[1.0, 0.0] for _ in texts]

    service, client = _ingest_service(_ingest_settings(rag_ingest_batch_size=1), SimpleNamespace(embed_batch=embed))
    entries = [CorpusEntry(source=f"s{i}", target=f"t{i}") for i in range(100)]
    progress = []
    assert await service.index(entries, progress_cb=lambda *args: progress.append(args)) == 100
    assert peak <= 3
    assert progress == [(n, 100) for n in range(1, 101)]
    assert all(call.kwargs["wait"] for call in client.upsert.await_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("result", ["acknowledged", "wait_timeout", None])
async def test_unconfirmed_write_is_not_reported_as_indexed(result):
    llm = SimpleNamespace(embed_batch=AsyncMock(return_value=[[1.0]]))
    service, client = _ingest_service(_ingest_settings(), llm)
    client.upsert.return_value = SimpleNamespace(status=result)
    progress = []
    with pytest.raises(TranslationError):
        await service.index([CorpusEntry(source="甲", target="A")], progress_cb=lambda *args: progress.append(args))
    assert not progress


@pytest.mark.asyncio
async def test_import_deduplicates_by_point_identity_and_last_row_deterministically_wins():
    llm = SimpleNamespace(embed_batch=AsyncMock(side_effect=lambda rows: [[1.0] for _ in rows]))
    service, client = _ingest_service(_ingest_settings(rag_ingest_batch_size=1), llm)
    rows = [
        CorpusEntry(source="月", target="Moon", context="old"),
        CorpusEntry(source="月", target="Moon", context="review", status="Done"),
        CorpusEntry(source="月", target="Moon", context="edited"),
        CorpusEntry(source="月", target="Luna", context="name"),
    ]
    progress = []
    assert await service.index(rows, progress_cb=lambda *args: progress.append(args)) == 4
    assert progress[-1] == (4, 4)
    points = [point for call in client.upsert.await_args_list for point in call.kwargs["points"]]
    assert sorted(p.payload["context"] for p in points) == ["edited", "name", "review"]
    assert len({p.id for p in points}) == len(points) == 3


@pytest.mark.asyncio
async def test_failed_hybrid_query_joins_all_diagnostics_before_return():
    cancelled = []
    gate = asyncio.Event()

    async def query(**kwargs):
        if "prefetch" in kwargs:
            await gate.wait()
            raise TranslationError("query failed")
        gate.set()
        try:
            await asyncio.sleep(1)
        finally:
            cancelled.append(kwargs["using"])

    service, client = _ingest_service(_ingest_settings(), SimpleNamespace(embed=AsyncMock(return_value=[1.0])))
    service._read_collection_size = AsyncMock(return_value=1)
    client.query_points = query
    with pytest.raises(TranslationError, match="query failed"):
        await service.search_with_diagnostics("hello")
    assert sorted(cancelled) == ["dense", "sparse"]


@pytest.mark.asyncio
async def test_concurrent_timeouts_cool_down_each_library_independently():
    service, _ = _ingest_service(_ingest_settings(rag_search_timeout=0.05), SimpleNamespace())

    async def slow(_collection):
        await asyncio.sleep(1)

    service._read_collection_size = slow
    libraries = ["first", "second"]
    errors = await asyncio.gather(
        *(service.search("hello", collection=c) for c in libraries), return_exceptions=True
    )
    assert all("超时" in str(error) for error in errors)
    for collection in libraries:
        with pytest.raises(TranslationError, match="暂时不可用"):
            await service.search("hello", collection=collection)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["index", "reset"])
async def test_index_and_reset_cover_collection_setup_with_the_writer_lock(tmp_path, operation):
    from app.config import Settings
    from app.utils.progress_tracker import ProgressConflictError

    svc = RAGService(Settings(_env_file=None, progress_dir=str(tmp_path)), AsyncMock())

    async def check_lock(collection):
        with pytest.raises(ProgressConflictError):
            svc.revisions.snapshot((collection,))
        raise RuntimeError("verified")

    svc._ensure_collection = check_lock
    svc.delete_collection = AsyncMock(return_value=True)
    with pytest.raises(RuntimeError, match="verified"):
        if operation == "reset":
            await svc.reset_collection()
        else:
            await svc.index([CorpusEntry(source="a", target="b")])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["protocol", "timeout", "decoding", "cancellation"])
async def test_read_recovery_is_bounded_and_does_not_retry_bad_data_or_cancellation(failure):
    from httpx import ReadTimeout, RemoteProtocolError
    from qdrant_client.http.exceptions import ResponseHandlingException

    service, client = _ingest_service(_ingest_settings(), SimpleNamespace(embed=AsyncMock(return_value=[1.0])))
    service._read_collection_size = AsyncMock(return_value=1)
    error = {
        "protocol": ResponseHandlingException(RemoteProtocolError("bad response")),
        "timeout": ResponseHandlingException(ReadTimeout("timeout")),
        "decoding": ResponseHandlingException(ValueError("invalid schema")),
        "cancellation": asyncio.CancelledError(),
    }[failure]
    client.query_points = AsyncMock(side_effect=error)
    with pytest.raises(type(error)):
        await service.search("query")
    assert client.query_points.await_count == (2 if failure == "protocol" else 1)
    service.llm_svc.embed.assert_awaited_once()
    client.upsert.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_reference_search_timeout_applies_to_both_attempts_and_cancels_the_read(disconnect):
    from httpx import RemoteProtocolError
    from qdrant_client.http.exceptions import ResponseHandlingException

    from app.services.reference_corpus_service import ReferenceCorpusService

    service = ReferenceCorpusService(_ingest_settings(rag_search_timeout=0.05))
    service._client_loop = asyncio.get_running_loop()
    events = []

    async def slow(**kwargs):
        if disconnect and not events:
            events.append("disconnected")
            raise ResponseHandlingException(RemoteProtocolError("connection closed"))
        try:
            await asyncio.Event().wait()
        finally:
            events.append("canceled")

    service._client_instance = SimpleNamespace(query_points=slow)
    with pytest.raises(TranslationError, match="超时"):
        async with asyncio.timeout(0.8):
            await service.search("月", collection="demo", required_source_aliases=["月"])
    expected = ["disconnected", "canceled"] if disconnect else ["canceled"]
    assert events == expected
    with pytest.raises(TranslationError, match="暂时不可用"):
        async with asyncio.timeout(0.8):
            await service.search("月", collection="demo", required_source_aliases=["月"])
    assert events == expected
