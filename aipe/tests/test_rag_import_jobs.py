from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile

from app.api import rag as rag_api
from app.services.import_jobs import ImportJobStore


def _settings(**overrides):
    values = {
        "upload_max_bytes": 1024 * 1024,
        "upload_max_rows": 200000,
        "rag_ingest_batch_size": 64,
        "rag_ingest_concurrency": 12,
        "rag_async_enabled": True,
        "rag_async_row_threshold": 5000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _corpus(rows: int) -> UploadFile:
    body = "source,target\n" + "".join(f"源{i},Target {i}\n" for i in range(rows))
    return UploadFile(
        file=BytesIO(body.encode()),
        filename="corpus.csv",
        headers=Headers({"content-type": "text/csv"}),
    )


class _FakeRagService:
    """记录调用并逐批回调 progress_cb 的假 RAGService。"""

    def __init__(self, *, batch: int = 64, fail: bool = False) -> None:
        self.collection = "langlobal_default"
        self.batch = batch
        self.fail = fail
        self.calls: list[dict] = []

    async def index(self, entries, *, collection=None, source_lang=None, target_lang=None, progress_cb=None, **_kwargs):
        self.calls.append(
            {
                "total": len(entries),
                "collection": collection,
                "source_lang": source_lang,
                "target_lang": target_lang,
            }
        )
        if self.fail:
            from app.errors import TranslationError

            raise TranslationError("[ERROR: AI_FAIL] embed_batch: gateway down")
        done = 0
        for _start in range(0, len(entries), self.batch):
            done = min(done + self.batch, len(entries))
            if progress_cb is not None:
                progress_cb(done, len(entries))
            await asyncio.sleep(0)
        return len(entries)


async def _drain_background_imports() -> None:
    if rag_api._background_imports:
        tasks = tuple(rag_api._background_imports)
        _, pending = await asyncio.wait(tasks, timeout=3)
        assert not pending, f"imports did not finish: {pending}"
        for task in tasks:
            if not task.cancelled():
                task.result()
        # Let the completion callback remove already-finished tasks.
        await asyncio.sleep(0)
        assert not rag_api._background_imports


@pytest.fixture
def store(tmp_path, monkeypatch):
    job_store = ImportJobStore(tmp_path / "_imports")
    monkeypatch.setattr(rag_api, "get_import_job_store", lambda: job_store)
    return job_store


# ---------- job 存储 ----------


def test_job_store_round_trip_and_interrupted_recovery(tmp_path):
    store = ImportJobStore(tmp_path / "_imports")
    job = store.create(
        collection="langlobal_x",
        project_id="project_x",
        filename="corpus.csv",
        total=1000,
        batch_size=64,
        concurrency=12,
    )
    assert job.status == "queued"

    loaded = store.get(job.job_id)
    assert loaded is not None
    assert loaded.collection == "langlobal_x"
    assert loaded.project_id == "project_x"

    job.status = "running"
    store.save(job)
    assert store.active_for_collection("langlobal_x") is not None

    assert store.mark_interrupted() == 1
    recovered = store.get(job.job_id)
    assert recovered is not None
    assert recovered.status == "interrupted"
    assert recovered.error is not None and recovered.error["code"] == "import_interrupted"
    assert recovered.finished_at is not None
    # 已经到终态的任务不会被重复回收
    assert store.mark_interrupted() == 0
    assert store.active_for_collection("langlobal_x") is None


def test_job_snapshot_exposes_percent_throughput_and_eta(tmp_path):
    store = ImportJobStore(tmp_path / "_imports")
    job = store.create(
        collection="langlobal_x", total=1000, batch_size=64, concurrency=12
    )
    assert job.to_dict()["percent"] == 0.0
    assert job.to_dict()["eta_seconds"] is None  # 尚未开始

    job.status = "running"
    job.started_at = (
        datetime.now(UTC) - timedelta(seconds=5)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")
    job.done = 250
    snapshot = job.to_dict()
    assert snapshot["percent"] == 25.0
    # 250 行 / 约 5 秒；允许计时抖动
    assert snapshot["throughput_rows_per_second"] is not None
    assert 40 <= snapshot["throughput_rows_per_second"] <= 50.0
    assert snapshot["eta_seconds"] is not None
    assert 14 <= snapshot["eta_seconds"] <= 20
    assert snapshot["status"] == "running"

    job.finish("succeeded")
    done_snapshot = job.to_dict()
    assert done_snapshot["percent"] == 25.0
    assert done_snapshot["eta_seconds"] is None
    assert done_snapshot["finished_at"] is not None


def test_job_list_filters_by_project_and_status(tmp_path):
    store = ImportJobStore(tmp_path / "_imports")
    first = store.create(collection="c1", project_id="p1", total=10, batch_size=8, concurrency=1)
    store.create(collection="c2", project_id="p2", total=10, batch_size=8, concurrency=1)
    first.finish("succeeded")
    store.save(first)

    assert len(store.list()) == 2
    assert [job.project_id for job in store.list(project_id="p1")] == ["p1"]
    assert [job.job_id for job in store.list(statuses=["succeeded"])] == [first.job_id]


# ---------- 上传端点 ----------


@pytest.mark.asyncio
async def test_corpus_upload_async_returns_job_and_tracks_progress(store):
    svc = _FakeRagService(batch=50)
    response = await rag_api.upload_corpus(
        file=_corpus(120),
        collection="langlobal_probe",
        project_id=None,
        source_lang="zh",
        target_lang="en",
        mode="async",
        svc=svc,
        projects=SimpleNamespace(),
        settings=_settings(),
    )

    assert response.status_code == 202
    body = __import__("json").loads(response.body)
    assert body["job_id"].startswith("imp_")
    assert body["status"] == "queued"
    assert body["total"] == 120
    assert body["collection"] == "langlobal_probe"

    await _drain_background_imports()

    job = store.get(body["job_id"])
    assert job is not None
    assert job.status == "succeeded"
    assert job.done == 120
    assert job.to_dict()["percent"] == 100.0
    assert job.error is None
    assert svc.calls[0]["collection"] == "langlobal_probe"
    assert svc.calls[0]["source_lang"] == "zh"


@pytest.mark.asyncio
async def test_corpus_upload_auto_mode_keeps_small_files_synchronous(store):
    svc = _FakeRagService()
    response = await rag_api.upload_corpus(
        file=_corpus(10),
        collection="langlobal_small",
        project_id=None,
        source_lang=None,
        target_lang=None,
        mode="auto",
        svc=svc,
        projects=SimpleNamespace(),
        settings=_settings(rag_async_row_threshold=5000),
    )

    assert response is not None
    assert getattr(response, "indexed", None) == 10
    assert response.job_id is None
    assert store.list() == []


@pytest.mark.asyncio
async def test_corpus_upload_auto_mode_switches_to_async_above_threshold(store):
    svc = _FakeRagService()
    response = await rag_api.upload_corpus(
        file=_corpus(60),
        collection="langlobal_big",
        project_id=None,
        source_lang=None,
        target_lang=None,
        mode="auto",
        svc=svc,
        projects=SimpleNamespace(),
        settings=_settings(rag_async_row_threshold=50),
    )

    assert response.status_code == 202
    await _drain_background_imports()
    assert store.list()[0].status == "succeeded"


@pytest.mark.asyncio
async def test_corpus_upload_rejects_second_import_on_same_collection(store):
    svc = _FakeRagService()
    running = store.create(
        collection="langlobal_busy", total=999, batch_size=64, concurrency=12
    )
    running.status = "running"
    store.save(running)

    with pytest.raises(HTTPException) as raised:
        await rag_api.upload_corpus(
            file=_corpus(20),
            collection="langlobal_busy",
            project_id=None,
            source_lang=None,
            target_lang=None,
            mode="async",
            svc=svc,
            projects=SimpleNamespace(),
            settings=_settings(),
        )

    assert raised.value.status_code == 409
    assert raised.value.detail["code"] == "import_in_progress"
    assert svc.calls == []


@pytest.mark.asyncio
async def test_corpus_upload_marks_job_failed_when_embedding_fails(store):
    svc = _FakeRagService(fail=True)
    response = await rag_api.upload_corpus(
        file=_corpus(20),
        collection="langlobal_fail",
        project_id=None,
        source_lang=None,
        target_lang=None,
        mode="async",
        svc=svc,
        projects=SimpleNamespace(),
        settings=_settings(),
    )
    await _drain_background_imports()

    job = store.get(__import__("json").loads(response.body)["job_id"])
    assert job is not None
    assert job.status == "failed"
    assert job.error is not None
    assert job.error["code"] == "embedding_failed"
    assert "AI_FAIL" in job.error["message"]


@pytest.mark.asyncio
async def test_import_job_endpoints_return_progress_and_404(store):
    job = store.create(
        collection="langlobal_x", total=10, batch_size=8, concurrency=1
    )
    detail = await rag_api.get_import_job(job.job_id)
    assert detail.job_id == job.job_id
    assert detail.status == "queued"

    listing = await rag_api.list_import_jobs(project_id=None, status_filter=None, limit=20)
    assert [item.job_id for item in listing.items] == [job.job_id]

    with pytest.raises(HTTPException) as raised:
        await rag_api.get_import_job("imp_missing")
    assert raised.value.status_code == 404


@pytest.mark.asyncio
async def test_disabled_async_mode_always_indexes_synchronously(store):
    svc = _FakeRagService()
    response = await rag_api.upload_corpus(
        file=_corpus(20),
        collection="langlobal_sync_only",
        project_id=None,
        source_lang=None,
        target_lang=None,
        mode="async",
        svc=svc,
        projects=SimpleNamespace(),
        settings=_settings(rag_async_enabled=False),
    )

    assert response.job_id is None
    assert response.indexed == 20
    assert store.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "auto"])
async def test_small_upload_cannot_bypass_an_active_import(store, mode):
    svc = _FakeRagService()
    store.create(collection="busy", total=2, batch_size=1, concurrency=1)
    with pytest.raises(HTTPException) as conflict:
        await rag_api.upload_corpus(
            file=_corpus(1), svc=svc, projects=SimpleNamespace(), settings=_settings(),
            collection="busy", project_id=None, source_lang=None, target_lang=None, mode=mode,
        )
    assert conflict.value.status_code == 409
    assert svc.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_competing_imports_cannot_start_during_synchronous_indexing(store, mode):
    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingService(_FakeRagService):
        async def index(self, entries, **kwargs):
            entered.set()
            await release.wait()
            return len(entries)

    async def upload(svc, requested):
        return await rag_api.upload_corpus(
            file=_corpus(1), svc=svc, projects=SimpleNamespace(), settings=_settings(),
            collection="shared", project_id=None, source_lang=None, target_lang=None, mode=requested,
        )

    first = asyncio.create_task(upload(BlockingService(), "sync"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        with pytest.raises(HTTPException) as conflict:
            await upload(_FakeRagService(), mode)
        assert conflict.value.status_code == 409
    finally:
        release.set()
        await first
        await _drain_background_imports()
    assert (await upload(_FakeRagService(), "sync")).indexed == 1


@pytest.mark.asyncio
async def test_other_process_startup_does_not_interrupt_a_live_job(store, tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()

    class Blocking(_FakeRagService):
        async def index(self, entries, **kwargs):
            entered.set()
            await release.wait()
            return len(entries)

    await rag_api.upload_corpus(
        file=_corpus(1), svc=Blocking(), projects=SimpleNamespace(), settings=_settings(),
        collection="live", project_id=None, source_lang=None, target_lang=None, mode="async",
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        other = ImportJobStore(tmp_path / "_imports")
        assert other.mark_interrupted() == 0
        assert other.active_for_collection("live").status == "running"
    finally:
        release.set()
        await _drain_background_imports()
    assert store.list()[0].status == "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ValueError, RuntimeError])
async def test_upstream_failure_does_not_publish_raw_exception_to_job_status(store, error, caplog):
    from app.schemas.rag import CorpusEntry

    class Malformed:
        async def index(self, *args, **kwargs):
            raise error("private-provider-content")

    job = store.create(collection="errors", total=1, batch_size=1, concurrency=1)
    await rag_api._run_import_job(
        job, entries=[CorpusEntry(source="甲", target="A")], svc=Malformed(), store=store
    )
    assert store.get(job.job_id).status == "failed"
    assert "private-provider-content" not in str(store.get(job.job_id).error)
    assert "private-provider-content" not in caplog.text


@pytest.mark.asyncio
async def test_queued_import_canceled_before_first_step_does_not_leave_a_busy_collection(store):
    response = await rag_api.upload_corpus(
        file=_corpus(1), svc=_FakeRagService(), projects=SimpleNamespace(), settings=_settings(),
        collection="instant", project_id=None, source_lang=None, target_lang=None, mode="async",
    )
    job_id = __import__("json").loads(response.body)["job_id"]
    for task in tuple(rag_api._background_imports):
        task.cancel()
    await _drain_background_imports()
    assert store.get(job_id).status == "canceled"
    assert store.active_for_collection("instant") is None


@pytest.mark.asyncio
async def test_same_name_sync_library_uploads_do_not_create_two_collections(store, tmp_path, monkeypatch):
    from app.services.rag_library_service import RAGLibraryRegistry

    registry = RAGLibraryRegistry(tmp_path / "libraries.json")
    monkeypatch.setattr(rag_api, "get_rag_library_registry", lambda: registry)
    entered, release = asyncio.Event(), asyncio.Event()

    class Index(_FakeRagService):
        async def list_collections(self):
            return []

        async def index(self, entries, **kwargs):
            self.calls.append(kwargs["collection"])
            if len(self.calls) == 1:
                entered.set()
                await release.wait()
            return len(entries)

    service = Index()

    async def upload(name):
        return await rag_api.upload_library(
            scope="global", name=name, file=_corpus(2), svc=service, settings=_settings(),
            project_id=None, source_lang="zh", target_lang="en", mode="sync",
        )

    first = asyncio.create_task(upload("Game Terms"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        with pytest.raises(HTTPException) as conflict:
            await upload("game  terms")
        assert conflict.value.status_code == 409
    finally:
        release.set()
        await first
    assert len(service.calls) == len(registry.list()) == 1
    assert service.calls[0] == registry.list()[0].collection


@pytest.mark.parametrize("zone", ["", "Z", "+00:00"])
def test_finished_import_rate_stops_changing_at_finish_time(store, zone):
    job = store.create(collection="corpus", total=500, batch_size=100, concurrency=1)
    job.done = 500
    job.finish("succeeded")
    job.started_at = "2025-01-01T00:00:00" + zone
    job.finished_at = "2025-01-01T00:00:05" + zone
    assert job.throughput() == 100.0
    store.save(job)
    assert store.get(job.job_id).throughput() == 100.0


@pytest.mark.parametrize(("field", "value"), [
    ("created_at", []), ("started_at", 123), ("collection", {}), ("total", "5"),
    ("total", -1), ("done", True), ("done", 999), ("concurrency", -1), ("error", "raw"),
    ("filename", None), ("status", "bogus"), ("project_id", []), ("job_id", "imp_000000000000"),
])
def test_invalid_import_job_cannot_break_listing_or_recovery(store, field, value):
    import json
    good = store.create(collection="valid", total=1, batch_size=1, concurrency=1)
    job = store.create(collection="broken", total=10, batch_size=1, concurrency=1)
    path = store.root / f"{job.job_id}.json"
    invalid = json.dumps({**job.to_dict(), field: value})
    path.write_text(invalid)
    assert store.get(job.job_id) is None
    assert [j.job_id for j in store.list()] == [good.job_id]
    assert store.mark_interrupted() == 1
    assert store.get(good.job_id).status == "interrupted"
    assert path.read_text() == invalid


def test_import_ids_require_full_match_and_preserve_unrelated_jobs(store):
    import json
    good = store.create(collection="active", total=1, batch_size=1, concurrency=1)
    good.finish("succeeded")
    store.save(good)
    assert not store.is_valid_job_id(good.job_id + "\n")
    other = store.create(collection="other", total=1, batch_size=1, concurrency=1)
    path = store.root / f"{other.job_id}.json"
    path.write_text(json.dumps({**other.to_dict(), "job_id": good.job_id}))
    assert store.mark_interrupted() == 0
    assert store.get(good.job_id).status == "succeeded"


@pytest.mark.asyncio
async def test_shutdown_waits_for_canceled_import_before_closing_clients(store, monkeypatch):
    from unittest.mock import AsyncMock

    from app import main
    from app.schemas.rag import CorpusEntry
    started = asyncio.Event()
    events = []

    class InFlight:
        async def index(self, *args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                events.append("index-stopped")

    async def close():
        events.append("closed")

    monkeypatch.setattr(main, "load_and_apply_on_startup", dict)
    monkeypatch.setattr(main, "get_import_job_store", lambda: store)
    monkeypatch.setattr(main, "_adopt_legacy_project_collections", AsyncMock())
    monkeypatch.setattr(main, "close_runtime_services", close)
    try:
        async with main.lifespan(main.app):
            job = store.create_if_idle(collection="shutdown", total=1, batch_size=1, concurrency=1)
            rag_api._spawn_import_job(job, entries=[CorpusEntry(source="月", target="Moon")], svc=InFlight(), store=store)
            await asyncio.wait_for(started.wait(), timeout=1)
        assert events == ["index-stopped", "closed"]
        assert not rag_api._background_imports
        assert store.get(job.job_id).status == "canceled"
        assert not store.busy("shutdown")
    finally:
        for task in tuple(rag_api._background_imports):
            task.cancel()
        await _drain_background_imports()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_stage", ["register", "list", "claim"])
async def test_legacy_adoption_storage_failure_does_not_prevent_startup(monkeypatch, failure_stage):
    from unittest.mock import AsyncMock, Mock

    from app import main

    project = SimpleNamespace(game="Game", name="P", qdrant_collection="private", collection_managed=True)
    profiles = Mock()
    profiles.list.return_value = [("p1", project)]
    rag = SimpleNamespace(list_collections=AsyncMock(return_value=[{"name": "private"}]))
    adopt = Mock(return_value=[])
    libraries = Mock()
    libraries.list.return_value = [SimpleNamespace(id="lib", collection="private", owner_project_id=None)]
    failing = {"register": adopt, "list": libraries.list, "claim": libraries.claim_project_collection}
    failing[failure_stage].side_effect = OSError("unavailable registry")
    monkeypatch.setattr(main, "get_project_registry", lambda: profiles)
    monkeypatch.setattr(main, "get_rag_service", lambda: rag)
    monkeypatch.setattr(main, "adopt_collections", adopt)
    monkeypatch.setattr(main, "get_rag_library_registry", lambda: libraries)

    await main._adopt_legacy_project_collections()
    failing[failure_stage].assert_called_once()
    if failure_stage != "claim":
        libraries.claim_project_collection.assert_not_called()


@pytest.mark.asyncio
async def test_lifespan_canceled_during_startup_closes_open_clients(monkeypatch):
    from unittest.mock import AsyncMock

    from app import main

    started = asyncio.Event()
    closed = AsyncMock()

    async def blocked_adoption():
        started.set()
        await asyncio.Event().wait()

    async def start():
        async with main.lifespan(main.app):
            pytest.fail("startup should have been canceled")

    monkeypatch.setattr(main, "load_and_apply_on_startup", dict)
    monkeypatch.setattr(main, "get_import_job_store", lambda: SimpleNamespace(mark_interrupted=lambda: 0))
    monkeypatch.setattr(main, "_adopt_legacy_project_collections", blocked_adoption)
    monkeypatch.setattr(main, "close_runtime_services", closed)
    task = asyncio.create_task(start())
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    closed.assert_awaited_once()
