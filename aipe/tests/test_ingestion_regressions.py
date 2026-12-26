"""Regression tests for spreadsheet parsing, provider alignment and resumable imports."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.rag import _run_import_job
from app.config import Settings
from app.errors import TerminologyError, TranslationError
from app.main import app
from app.schemas.rag import CorpusEntry
from app.services.import_jobs import ImportJobStore
from app.services.llm_service import LLMService
from app.services.terminology_service import reset_terminology_service
from app.utils.file_parser import (
    parse_corpus_bytes,
    parse_terminology_bytes,
    parse_text_bytes,
)
from app.utils.glossary_import import parse_pm_glossary
from app.utils.progress_tracker import (
    ProgressConflictError,
    ProgressTracker,
)
from scripts import ingest_corpus


def _cli_service(tmp_path):
    from app.services.rag_service import RAGService

    service = RAGService(Settings(_env_file=None, progress_dir=str(tmp_path), qdrant_collection="sample"), None)
    service.index = AsyncMock(return_value=1)
    service._ensure_collection = AsyncMock()
    service.reset_collection = AsyncMock()
    service.aclose = AsyncMock()
    return service


def test_xlsx_candidates_across_sheets_and_contexts():
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, translations in [("天体", ["Moon", "Luna"]), ("人名", ["Luna"])]:
            pd.DataFrame({"source": "月", "target": translations}).to_excel(
                writer, sheet_name=name, index=False
            )
    rows = parse_terminology_bytes(buf.getvalue(), "terms.xlsx")
    assert [(r["target"], r["category"]) for r in rows] == [
        ("Moon", "天体"), ("Luna", "天体"), ("Luna", "人名")
    ]


def test_paired_csv_preserves_distinct_notes_and_drops_only_exact_duplicates():
    data = "source,target,notes\n月,Moon,天体\n月,Moon,人名\n月,Moon,天体\n"
    rows = parse_terminology_bytes(data.encode(), "terms.csv")
    assert [r["notes"] for r in rows] == ["天体", "人名"]


def test_terminology_listing_paginates_candidates():
    reset_terminology_service()
    try:
        client = TestClient(app)
        upload = client.post("/api/v1/terminology/upload", files={
            "file": ("terms.csv", "source,target\n月,Moon\n月,Luna\n".encode())
        })
        assert upload.status_code == 200 and upload.json()["total"] == 2
        pages = [
            client.get("/api/v1/terminology", params={"offset": i, "limit": 1}).json()
            for i in (0, 1)
        ]
        assert all(page["total"] == 2 for page in pages)
        assert {page["items"][0]["target"] for page in pages} == {"Moon", "Luna"}
    finally:
        reset_terminology_service()


@pytest.mark.parametrize("literal", ["NA", "N/A", "NULL", "NaN", "None"])
def test_missing_value_spellings_are_game_text(literal):
    data = f"source,target\n{literal},OK\n,blank\n".encode()
    for parse in [parse_text_bytes, parse_terminology_bytes, parse_corpus_bytes]:
        assert [r["source"] for r in parse(data, "terms.csv")] == [literal]


def test_pm_import_rejects_duplicate_language_columns_instead_of_overwriting():
    with pytest.raises(TerminologyError, match="en"):
        parse_pm_glossary("source,en,英语\n月,Moon,Luna".encode(), "terms.csv", ["en"])


@pytest.mark.asyncio
@pytest.mark.parametrize("indices", [[0, 0], [0, 2], [1], [-1, 0], [0, 1, 2], [1, 0]])
async def test_embedding_response_must_be_a_permutation(monkeypatch, indices):
    svc = LLMService(Settings(_env_file=None))
    response = SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[float(i)]) for i in indices])
    monkeypatch.setattr(svc._embed_client.embeddings, "create", AsyncMock(return_value=response))
    try:
        if indices == [1, 0]:
            assert await svc.embed_batch(["甲", "乙"]) == [[0.0], [1.0]]
        else:
            with pytest.raises(TranslationError):
                await svc.embed_batch(["甲", "乙"])
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_partial_index_is_not_success(tmp_path):
    store = ImportJobStore(tmp_path)
    job = store.create(collection="sample", total=2, batch_size=2, concurrency=1)
    rows = [CorpusEntry(source=s, target=s) for s in ["a", "b"]]
    await _run_import_job(job, entries=rows, svc=SimpleNamespace(index=AsyncMock(return_value=1)), store=store)
    saved = store.get(job.job_id)
    assert saved.status == "failed" and saved.done == 1


@pytest.mark.asyncio
async def test_legacy_progress_cannot_change_project(tmp_path):
    tracker = ProgressTracker("legacy", tmp_path)
    args = {"total": 1, "batch_size": 1, "total_batches": 1, "sources": ["a"]}
    await tracker.init(**args)
    with pytest.raises(ProgressConflictError, match="project_id"):
        await tracker.init(**args, context={"project_id": "other"})


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["source", "collection", "empty_reset", "failed_reset"])
async def test_corpus_resume_is_bound_to_data_and_collection(tmp_path, monkeypatch, change):
    args = SimpleNamespace(
        source_lang="zh", target_lang="en", reset=False, corpus=tmp_path / "data.xlsx",
        offset=0, limit=0, progress=tmp_path / "progress.json", chunk_size=2, concurrency=1,
    )
    svc = _cli_service(tmp_path)
    rows = [CorpusEntry(source="old", target="a")]
    monkeypatch.setattr(ingest_corpus, "_read_corpus", lambda _, **kwargs: rows)
    monkeypatch.setattr(ingest_corpus, "RAGService", Mock(return_value=svc))
    monkeypatch.setattr(ingest_corpus, "get_llm_service", Mock())
    await ingest_corpus._run(args)
    await ingest_corpus._run(args)
    assert svc.index.await_count == 1
    if change == "empty_reset":
        args.reset = True
        rows.clear()
        await ingest_corpus._run(args)
        svc.reset_collection.assert_not_awaited()
    elif change == "failed_reset":
        args.reset = True
        svc.index.side_effect = RuntimeError("offline")
        with pytest.raises(RuntimeError):
            await ingest_corpus._run(args)
        args.reset = False
        svc.index.side_effect = None
        await ingest_corpus._run(args)
        assert svc.index.await_count == 3
    else:
        if change == "source":
            rows[0] = CorpusEntry(source="new", target="a")
        else:
            svc.collection = "other"
        with pytest.raises(ValueError, match="progress"):
            await ingest_corpus._run(args)
        assert svc.index.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "reset"])
async def test_qdrant_service_failure_is_not_a_missing_collection(monkeypatch, operation):
    from qdrant_client.http.exceptions import UnexpectedResponse

    from app.services.rag_service import RAGService

    unavailable = UnexpectedResponse(503, "Unavailable", b"", {})
    client = AsyncMock()
    client.get_collection.side_effect = unavailable
    client.delete_collection.side_effect = unavailable
    monkeypatch.setattr(RAGService, "_client", property(lambda _: client))
    svc = RAGService(Settings(_env_file=None), SimpleNamespace(embed=AsyncMock(return_value=[1.0])))
    with pytest.raises(UnexpectedResponse):
        if operation == "reset":
            await svc.reset_collection()
        else:
            await svc.count()
    client.create_collection.assert_not_awaited()
    if operation == "reset":
        client.get_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_unreadable_progress_cannot_be_overwritten(tmp_path):
    tracker = ProgressTracker("broken", tmp_path)
    tracker.file_path.write_text('{"task_id":"broken",')
    with pytest.raises(ProgressConflictError):
        await tracker.save_batch(0, [{"source": "abc"}])
    assert tracker.file_path.read_text() == '{"task_id":"broken",'


@pytest.mark.parametrize("header", ["source,target,target", "source,en,target"])
def test_ambiguous_generic_target_is_not_silently_discarded(header):
    with pytest.raises(TerminologyError):
        parse_pm_glossary(f"{header}\n月,Moon,Luna".encode(), "t.csv", ["en"])


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish", "content"), [
    ("length", "This sentence was"),
    ("content_filter", "Redacted"), ("stop", None), ("stop", ["not", "text"]),
])
async def test_provider_cannot_promote_truncated_or_invalid_output(monkeypatch, finish, content):
    svc = LLMService(Settings(_env_file=None))
    response = SimpleNamespace(choices=[
        SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=content))
    ])
    monkeypatch.setattr(svc._chat_client.chat.completions, "create", AsyncMock(return_value=response))
    try:
        with pytest.raises(TranslationError):
            await svc.translate("原文")
        assert await svc.classify([]) == ""
        assert await svc.translate("JSON", json_output=True) == ""
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["translate", "embed"])
async def test_zero_retries_still_makes_one_call(monkeypatch, kind):
    svc = LLMService(Settings(_env_file=None, llm_max_retries=0))
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="OK"))],
        data=[SimpleNamespace(index=0, embedding=[0.5, 0.25])],
    )
    create = AsyncMock(return_value=response)
    monkeypatch.setattr(svc._chat_client.chat.completions, "create", create)
    monkeypatch.setattr(svc._embed_client.embeddings, "create", create)
    try:
        assert await getattr(svc, kind)("word") == ("OK" if kind == "translate" else [0.5, 0.25])
        assert create.await_count == 1
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["translate", "embed"])
@pytest.mark.parametrize("status", [400, 429, 503])
async def test_provider_error_does_not_leak_or_sleep_after_last_try(monkeypatch, kind, status, caplog):
    import httpx
    from openai import APIStatusError, RateLimitError

    svc = LLMService(Settings(_env_file=None, llm_max_retries=1))
    response = httpx.Response(status, request=httpx.Request("POST", "https://test.invalid/"))
    error = RateLimitError if status == 429 else APIStatusError
    create = AsyncMock(side_effect=error("PRIVATE_SENTENCE", response=response, body=None))
    sleep = AsyncMock()
    monkeypatch.setattr(svc._chat_client.chat.completions, "create", create)
    monkeypatch.setattr(svc._embed_client.embeddings, "create", create)
    monkeypatch.setattr("app.services.llm_service.asyncio.sleep", sleep)
    try:
        with pytest.raises(TranslationError) as exc:
            await getattr(svc, kind)("word")
        assert create.await_count == 1
        assert "PRIVATE_SENTENCE" not in str(exc.value) + caplog.text
        sleep.assert_not_awaited()
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["translate", "embed"])
async def test_provider_retries_only_transient_failures_then_stops(monkeypatch, kind):
    import httpx
    from openai import APIStatusError

    svc = LLMService(Settings(_env_file=None, llm_max_retries=3))
    response = httpx.Response(503, request=httpx.Request("POST", "https://test.invalid/"))
    create = AsyncMock(side_effect=[
        APIStatusError("busy", response=response, body=None),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Success"))],
            data=[SimpleNamespace(index=0, embedding=[0.5])],
        ),
    ])
    sleep = AsyncMock()
    monkeypatch.setattr(svc._chat_client.chat.completions, "create", create)
    monkeypatch.setattr(svc._embed_client.embeddings, "create", create)
    monkeypatch.setattr("app.services.llm_service.asyncio.sleep", sleep)
    try:
        assert await getattr(svc, kind)("word") == ("Success" if kind == "translate" else [0.5])
        assert create.await_count == 2 and sleep.await_count == 1
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("vectors", [
    [[], []], [[1, 2], [3]], [[1], [2]], [[1, float("inf")], [2, 3]],
    [[1, 2], ["bad", 0]], [[1, 2], [None, 3]], [[1, 2], [True, 3]],
])
async def test_embedding_vectors_must_match_dimension_and_be_finite(monkeypatch, vectors):
    svc = LLMService(Settings(_env_file=None, embedding_dimensions=2))
    response = SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=vector) for i, vector in enumerate(vectors)
    ])
    monkeypatch.setattr(svc._embed_client.embeddings, "create", AsyncMock(return_value=response))
    try:
        with pytest.raises(TranslationError):
            await svc.embed_batch(["a", "b"])
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_embedding_endpoint_strips_userinfo_query_and_path():
    svc = LLMService(Settings(
        _env_file=None,
        embedding_base_url="https://user:private@test.invalid:8044/custom?token=private",
    ))
    try:
        assert svc._embedding_endpoint() == "https://test.invalid:8044"
    finally:
        await svc.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    None, [None], [SimpleNamespace(index=False, embedding=[1.0])],
    [SimpleNamespace(index=0, embedding=None)],
])
async def test_embedding_rejects_invalid_item_shape_without_crashing(monkeypatch, data):
    svc = LLMService(Settings(_env_file=None))
    create = AsyncMock(return_value=SimpleNamespace(data=data))
    monkeypatch.setattr(svc._embed_client.embeddings, "create", create)
    try:
        with pytest.raises(TranslationError):
            await svc.embed_batch(["a"])
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_embedding_preserves_order_and_truncates_uniformly(monkeypatch):
    svc = LLMService(Settings(_env_file=None, embedding_dimensions=2))
    response = SimpleNamespace(data=[
        SimpleNamespace(index=1, embedding=[4.0, 5.0, 6.0]),
        SimpleNamespace(index=0, embedding=[1.0, 2.0, 3.0]),
    ])
    monkeypatch.setattr(svc._embed_client.embeddings, "create", AsyncMock(return_value=response))
    try:
        assert await svc.embed_batch(["a", "b"]) == [[1.0, 2.0], [4.0, 5.0]]
    finally:
        await svc.aclose()


def test_invalid_embedding_dimensions_rejected_before_request():
    with pytest.raises(ValueError, match="embedding_dimensions"):
        Settings(_env_file=None, embedding_dimensions=0)


@pytest.mark.asyncio
async def test_truncated_provider_output_is_never_saved_as_a_success(tmp_path, monkeypatch):
    from app.services.batch_processor import BatchProcessor
    from app.services.style_guide_service import StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline

    settings = Settings(_env_file=None, progress_dir=str(tmp_path), batch_sleep=0)
    svc = LLMService(settings)
    pipeline = TranslationPipeline(TerminologyService(), SimpleNamespace(collection="test"), StyleGuideService(), svc)
    batch = BatchProcessor(pipeline, settings)
    options = {"enable_rag": False, "content_types": ["剧情"]}
    create = AsyncMock(side_effect=[
        SimpleNamespace(choices=[SimpleNamespace(
            finish_reason=finish, message=SimpleNamespace(content=text),
        )]) for finish, text in [("length", "Partially"), ("stop", "Complete")]
    ])
    monkeypatch.setattr(svc._chat_client.chat.completions, "create", create)
    try:
        first = await batch.process(["原文"], "retry", **options)
        assert first.results[0].status == "error"
        second = await batch.process(["原文"], "retry", **options)
        assert second.results[0].translation == "Complete"
        assert batch.get_task_status("retry").results == second.results
    finally:
        await svc.aclose()


@pytest.mark.asyncio
async def test_cli_indexes_selected_languages_and_context(tmp_path, monkeypatch):
    path = tmp_path / "terms.xlsx"
    pd.DataFrame([{"id": "A", "zh": "月", "ja": "月です", "en": "Moon", "context": "sky"}]).to_excel(path, index=False)
    args = SimpleNamespace(
        source_lang="en", target_lang="ja", reset=False, corpus=path, offset=0, limit=0,
        progress=tmp_path / "progress.json", chunk_size=2, concurrency=1,
    )
    svc = _cli_service(tmp_path)
    monkeypatch.setattr(ingest_corpus, "RAGService", Mock(return_value=svc))
    monkeypatch.setattr(ingest_corpus, "get_llm_service", Mock())
    await ingest_corpus._run(args)
    assert svc.index.await_args.args[0] == [CorpusEntry(source="Moon", target="月です", context="sky")]


@pytest.mark.asyncio
async def test_cli_caps_live_tasks_and_applies_latest_metadata_across_chunks(tmp_path):
    import asyncio

    from app.services.rag_service import RAGService
    settings = Settings(_env_file=None, progress_dir=str(tmp_path))
    service = RAGService(settings, None)
    service._ensure_collection = AsyncMock()
    peak = 0
    writes = {}
    start = len(asyncio.all_tasks())

    async def index(chunk, **kwargs):
        nonlocal peak
        peak = max(peak, len(asyncio.all_tasks()) - start)
        for row in chunk:
            await asyncio.sleep(0.02 if row.context == "old" else 0)
            writes[row.source] = row.context
        return len(chunk)

    service.index = index
    rows = [CorpusEntry(source="A", target="B", context="old")]
    rows.extend(CorpusEntry(source=str(i), target="other") for i in range(42))
    rows.append(CorpusEntry(source="A", target="B", context="latest"))
    args = SimpleNamespace(progress=tmp_path / "cli.json", reset=False, chunk_size=1, concurrency=3)
    await ingest_corpus._ingest(args, rows, service, "en", "de")
    assert writes["A"] == "latest"
    assert 1 < peak <= 3
    assert ingest_corpus._load_progress(args.progress)["indexed"] == len(rows)


@pytest.mark.asyncio
async def test_cli_must_not_reuse_completed_ingest_after_target_reset(tmp_path):
    import asyncio

    from app.services.rag_service import RAGService
    settings = Settings(_env_file=None, progress_dir=str(tmp_path))
    service = RAGService(settings, SimpleNamespace(embed_batch=AsyncMock(return_value=[[1.0]])))
    service._ensure_collection = AsyncMock()
    service._client_loop = asyncio.get_running_loop()
    service._client_instance = SimpleNamespace(
        upsert=AsyncMock(return_value=SimpleNamespace(status="completed")), delete_collection=AsyncMock(return_value=True),
    )
    rows = [CorpusEntry(source="A", target="B")]
    args = SimpleNamespace(progress=tmp_path / "cli.json", reset=False, chunk_size=1, concurrency=1)
    await ingest_corpus._ingest(args, rows, service, "en", "de")
    await service.delete_collection(service.collection)
    with pytest.raises(ValueError, match="progress"):
        await ingest_corpus._ingest(args, rows, service, "en", "de")


@pytest.mark.asyncio
async def test_cli_reset_never_overwrites_source_file(tmp_path, monkeypatch):
    path = tmp_path / "terms.csv"
    data = b"source,target\nMoon,Luna\n"
    path.write_bytes(data)
    args = SimpleNamespace(
        source_lang="en", target_lang="ja", reset=True, corpus=path, offset=0, limit=0,
        progress=path, chunk_size=2, concurrency=1,
    )
    svc = _cli_service(tmp_path)
    monkeypatch.setattr(ingest_corpus, "RAGService", Mock(return_value=svc))
    monkeypatch.setattr(ingest_corpus, "get_llm_service", Mock())
    with pytest.raises(ValueError, match="progress"):
        await ingest_corpus._run(args)
    assert path.read_bytes() == data
    svc.reset_collection.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("issue", [
    "empty", "mismatch", "duplicate_alias", "duplicate_chunk", "blank_text", "missing_key",
    "wrong_type", "duplicate_key", "zero_batch", "unconfirmed", "ok",
])
async def test_sparse_reference_index_preflights_before_reset_and_confirms_writes(tmp_path, monkeypatch, issue):
    import json

    from app.utils.progress_tracker import CorpusRevisions
    from scripts import index_reference_sparse as sparse

    args = SimpleNamespace(
        collection="lom_reference_verify", reset=True, batch_size=0 if issue == "zero_batch" else 2,
        chunks=tmp_path / "chunks.jsonl", alias_map=tmp_path / "aliases.jsonl",
    )
    settings = Settings(_env_file=None, progress_dir=str(tmp_path / "progress"))
    client = AsyncMock()
    client.collection_exists.return_value = True
    client.delete_collection.return_value = client.create_collection.return_value = True
    client.upsert.return_value = SimpleNamespace(status="acknowledged" if issue == "unconfirmed" else "completed")
    client.count.return_value = SimpleNamespace(count=1)
    monkeypatch.setattr(sparse, "get_settings", lambda: settings)
    monkeypatch.setattr(sparse, "AsyncQdrantClient", lambda **kw: client)
    chunk = {"chunk_id": "a", "text": "Moon", "chapter_title": "Sky", "sha256": "saved"}
    alias = {
        "chunk_id": "a", "chapter_number": 1, "line_start": 1, "line_end": 2,
        "source_aliases": ["月"], "client_terms": [], "sparse_search_text": "月 Moon",
    }
    if issue == "mismatch":
        alias["chunk_id"] = "b"
    if issue == "blank_text":
        alias["sparse_search_text"] = "  "
    if issue == "missing_key":
        del chunk["chapter_title"]
    if issue == "wrong_type":
        alias["source_aliases"] = "月"
    chunk_line = json.dumps(chunk) + "\n"
    if issue == "duplicate_key":
        chunk_line = '{"text": "duplicate", ' + chunk_line[1:]
    args.chunks.write_text("" if issue == "empty" else chunk_line * (2 if issue == "duplicate_chunk" else 1))
    args.alias_map.write_text("" if issue == "empty" else (json.dumps(alias) + "\n") * (2 if issue == "duplicate_alias" else 1))
    if issue == "ok":
        await sparse.command_index(args)
        client.delete_collection.assert_awaited_once()
        client.close.assert_awaited_once()
    elif issue == "unconfirmed":
        with pytest.raises(TranslationError):
            await sparse.command_index(args)
        client.count.assert_not_called()
    else:
        with pytest.raises((ValueError, SystemExit)):
            await sparse.command_index(args)
        client.delete_collection.assert_not_called()
        client.create_collection.assert_not_called()
    assert bool(CorpusRevisions(settings.progress_dir).snapshot((args.collection,))) == (issue in {"ok", "unconfirmed"})


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [
    ("chunk_size", 0), ("chunk_size", -1), ("concurrency", 0), ("concurrency", -1),
])
async def test_invalid_cli_limits_never_reset_an_existing_library(tmp_path, monkeypatch, field, value):
    source = tmp_path / "import.xlsx"
    pd.DataFrame({"source": ["A"], "target": ["B"]}).to_excel(source, index=False)
    args = SimpleNamespace(
        source_lang="en", target_lang="de", reset=True, corpus=source, offset=0, limit=0,
        progress=tmp_path / "state.json", chunk_size=2, concurrency=1,
    )
    setattr(args, field, value)
    svc = _cli_service(tmp_path)
    monkeypatch.setattr(ingest_corpus, "RAGService", Mock(return_value=svc))
    monkeypatch.setattr(ingest_corpus, "get_llm_service", Mock())
    with pytest.raises(ValueError):
        await ingest_corpus._run(args)
    svc.reset_collection.assert_not_awaited()
    assert not args.progress.exists()


@pytest.mark.parametrize("raw", [
    '{"completed_offset":0,"indexed":0,"indexed":0}',
    '{"completed_offset":0,"indexed":0,"other":NaN}',
    '{"completed_offset":0,"indexed":0,"nested":{"port":0,"port":1}}',
])
def test_corpus_progress_rejects_lossy_json(tmp_path, raw):
    path = tmp_path / "cli.json"
    path.write_text(raw)
    with pytest.raises(ValueError, match="progress"):
        ingest_corpus._load_progress(path)
    assert path.read_text() == raw


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "value"), [
    ("qdrant_host", "new-db"), ("qdrant_port", 7777),
    ("embedding_model", "other"), ("embedding_dimensions", 128),
    ("embedding_base_url", "https://offline.invalid/other"), ("llm_base_url", "https://new.invalid"),
])
async def test_cli_does_not_reuse_progress_across_databases_or_embeddings(tmp_path, field, value):
    svc = _cli_service(tmp_path)
    svc.settings.llm_base_url = "http://user:PRIVATE@offline.invalid"
    svc.settings.embedding_base_url = None
    args = SimpleNamespace(progress=tmp_path / "log.json", chunk_size=1, concurrency=1, reset=False)
    rows = [CorpusEntry(source="a", target="b")]
    await ingest_corpus._ingest(args, rows, svc, "en", "de")
    before = args.progress.read_text()
    assert "PRIVATE" not in before
    svc.settings.embedding_api_key = "rotated"
    await ingest_corpus._ingest(args, rows, svc, "en", "de")
    setattr(svc.settings, field, value)
    with pytest.raises(ValueError, match="progress"):
        await ingest_corpus._ingest(args, rows, svc, "en", "de")
    assert args.progress.read_text() == before
    svc.index.assert_awaited_once()


@pytest.mark.asyncio
async def test_cli_must_not_trust_progress_when_revision_and_local_state_disappear(tmp_path):
    import json

    svc = _cli_service(tmp_path)
    args = SimpleNamespace(progress=tmp_path / "log.json", chunk_size=1, concurrency=1, reset=False)
    rows = [CorpusEntry(source="a", target="b")]
    await ingest_corpus._ingest(args, rows, svc, "en", "de")
    saved = json.loads(args.progress.read_bytes())
    saved.pop("revision", None)
    args.progress.write_text(json.dumps(saved))
    for version in (tmp_path / ".rag").glob("*.version"):
        version.unlink()
    with pytest.raises(ValueError, match="progress"):
        await ingest_corpus._ingest(args, rows, svc, "en", "de")
    svc.index.assert_awaited_once()
