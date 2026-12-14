from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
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
    while rag_api._background_imports:
        await asyncio.gather(*list(rag_api._background_imports), return_exceptions=True)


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
        datetime.now(timezone.utc) - timedelta(seconds=5)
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

    assert not isinstance(response, type(None))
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
