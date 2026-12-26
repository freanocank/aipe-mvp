"""translate API 端到端：覆盖 /translate、/translate/file、/translate/task/{id}、/csv。

LLM/RAG 通过依赖注入替换为 fake，不依赖外部服务。
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import (
    get_batch_processor,
    get_translation_pipeline,
)
from app.main import app
from app.schemas.translate import TranslationResult
from app.services.batch_processor import BatchProcessor
from app.services.project_service import get_project_resource_manager


class FakePipeline:
    async def translate_single(
        self,
        text,
        *,
        enable_rag=True,
        rag_threshold=None,
        rag_top_k=None,
        content_type=None,
        rag_collection=None,
        enable_web_search=False,
        web_search_dense_threshold=None,
        enable_vision=True,
        project_id=None,
        use_tm_exact_match=False,
        **_context,
    ):
        if not text or not text.strip():
            return TranslationResult(source=text, translation="", status="error", error_msg="empty")
        return TranslationResult(
            source=text,
            translation=text.upper(),
            status="success",
        )


def _override(processor: BatchProcessor, project_resources=None):
    app.dependency_overrides[get_batch_processor] = lambda: processor
    app.dependency_overrides[get_translation_pipeline] = lambda: processor.pipeline
    if project_resources is not None:
        app.dependency_overrides[get_project_resource_manager] = lambda: project_resources


def _clear_overrides():
    app.dependency_overrides.clear()


def test_translate_inline_batch(tmp_path):
    settings = Settings(progress_dir=str(tmp_path), batch_size=2)
    proc = BatchProcessor(FakePipeline(), settings)  # type: ignore[arg-type]
    _override(proc)
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/translate",
                json={"texts": ["你好", "世界", "燕云"], "batch_size": 2, "enable_rag": False},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 3
        assert data["completed"] == 3
        assert data["status"] == "completed"
        assert [r["translation"] for r in data["results"]] == ["你好".upper(), "世界".upper(), "燕云".upper()]
    finally:
        _clear_overrides()


def test_translate_empty_texts_400(tmp_path):
    settings = Settings(progress_dir=str(tmp_path))
    proc = BatchProcessor(FakePipeline(), settings)  # type: ignore[arg-type]
    _override(proc)
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/translate", json={"texts": []})
        assert resp.status_code == 400
    finally:
        _clear_overrides()


def test_translate_file_txt_and_csv_export(tmp_path):
    settings = Settings(progress_dir=str(tmp_path), batch_size=2)
    proc = BatchProcessor(FakePipeline(), settings)  # type: ignore[arg-type]
    _override(proc)
    try:
        with TestClient(app) as client:
            txt = "你好\n世界\n\n燕云".encode()
            resp = client.post(
                "/api/v1/translate/file",
                files={"file": ("input.txt", txt, "text/plain")},
                data={
                    "batch_size": "2",
                    "enable_rag": "false",
                    "task_id": "task_csv",
                },
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["completed"] == 3

            # 查询任务
            r2 = client.get("/api/v1/translate/task/task_csv")
            assert r2.status_code == 200
            assert r2.json()["completed"] == 3

            # 导出 CSV
            r3 = client.get("/api/v1/translate/task/task_csv/csv")
            assert r3.status_code == 200
            assert "text/csv" in r3.headers["content-type"]
            body = r3.content.decode("utf-8-sig")
            lines = [line for line in body.splitlines() if line]
            assert lines[0] == (
                "source,translation,translation_reason,status,content_type,terminology_used,"
                "rag_references,tm_exact_match_used,tm_exact_match_source,tm_exact_match_target,"
                "tm_exact_match_status,tm_exact_match_score,web_references,web_search_triggered,"
                "image_analysis,error_msg"
            )
            assert any("世界" in line and "世界".upper() in line for line in lines[1:])
    finally:
        _clear_overrides()


def test_get_unknown_task_404(tmp_path):
    settings = Settings(progress_dir=str(tmp_path))
    proc = BatchProcessor(FakePipeline(), settings)  # type: ignore[arg-type]
    _override(proc)
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/translate/task/no_such").status_code == 404
            assert client.get("/api/v1/translate/task/no_such/csv").status_code == 404
    finally:
        _clear_overrides()


def test_translate_json_forwards_parallel_dialog_context(tmp_path):
    class FakeDialogPipeline(FakePipeline):
        def __init__(self):
            self.dialog_calls = []

        async def translate_dialog(self, sources, speakers, **kwargs):
            self.dialog_calls.append((list(sources), list(speakers), kwargs))
            return [
                TranslationResult(source=source, translation=source.upper(), status="success")
                for source in sources
            ]

    pipeline = FakeDialogPipeline()
    processor = BatchProcessor(
        pipeline,  # type: ignore[arg-type]
        Settings(progress_dir=str(tmp_path), batch_size=50),
    )
    _override(processor)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/translate",
                json={
                    "project_id": None,
                    "texts": ["第一句", "第二句"],
                    "content_types": ["剧情", "剧情"],
                    "dialog_ids": ["scene-1", "scene-1"],
                    "speakers": ["甲", "乙"],
                    "times": [2.0, 1.0],
                    "addressees": ["乙", "甲"],
                    "scene_ids": ["scene.demo", "scene.demo"],
                    "relationship_stages": ["early", "early"],
                    "scene_tones": ["guarded", "guarded"],
                    "context_notes": ["later", "earlier"],
                    "enable_rag": False,
                    "task_id": "json_dialog_context",
                },
            )
        assert response.status_code == 200, response.text
        assert len(pipeline.dialog_calls) == 1
        sources, speakers, kwargs = pipeline.dialog_calls[0]
        assert sources == ["第二句", "第一句"]
        assert speakers == ["乙", "甲"]
        assert kwargs["addressees"] == ["甲", "乙"]
        assert kwargs["scene_ids"] == ["scene.demo", "scene.demo"]
        assert kwargs["context_notes"] == ["earlier", "later"]
    finally:
        _clear_overrides()


def test_translate_file_uses_project_workbook_layout_and_auto_dialog_mode(tmp_path):
    class FakeDialogPipeline(FakePipeline):
        def __init__(self):
            self.dialog_calls = []

        async def translate_dialog(self, sources, speakers, **kwargs):
            self.dialog_calls.append((list(sources), list(speakers), kwargs))
            return [
                TranslationResult(source=source, translation=source.upper(), status="success")
                for source in sources
            ]

    content_scope = {
        "workbook_layout": {
            "sheet": "试译",
            "sections": [
                {
                    "id": "dialogue",
                    "row_start": 2,
                    "row_end": 3,
                    "source_column": "B",
                    "speaker_column": "A",
                    "content_type": "剧情",
                    "dialog_id": "scene.demo",
                    "scene_id": "scene.demo",
                    "use_row_as_time": True,
                }
            ],
        }
    }

    class FakeProjectResources:
        def profile(self, project_id):
            assert project_id == "demo/zh-en"
            return SimpleNamespace(content_scope=content_scope, source_lang="zh", target_lang="en", target_langs=("en",))

    cover = pd.DataFrame([["说明页"]])
    trial = pd.DataFrame(
        [
            ["角色", "原文"],
            ["奥黛丽", "下午好。"],
            ["阿尔杰", "这是配方。"],
        ]
    )
    workbook = io.BytesIO()
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        cover.to_excel(writer, sheet_name="说明", header=False, index=False)
        trial.to_excel(writer, sheet_name="试译", header=False, index=False)

    pipeline = FakeDialogPipeline()
    processor = BatchProcessor(
        pipeline,  # type: ignore[arg-type]
        Settings(progress_dir=str(tmp_path), batch_size=50),
    )
    _override(processor, FakeProjectResources())
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/translate/file",
                files={
                    "file": (
                        "trial.xlsx",
                        workbook.getvalue(),
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
                },
                data={
                    "project_id": "demo/zh-en",
                    "enable_rag": "false",
                    "task_id": "profile_layout_dialog",
                },
            )
        assert response.status_code == 200, response.text
        assert response.json()["completed"] == 2
        assert len(pipeline.dialog_calls) == 1
        sources, speakers, kwargs = pipeline.dialog_calls[0]
        assert sources == ["下午好。", "这是配方。"]
        assert speakers == ["奥黛丽", "阿尔杰"]
        assert kwargs["dialog_id"] == "scene.demo"
        assert kwargs["scene_ids"] == ["scene.demo", "scene.demo"]
    finally:
        _clear_overrides()


def test_translation_rejects_misaligned_rows_before_dispatch(tmp_path):
    processor = BatchProcessor(FakePipeline(), Settings(progress_dir=str(tmp_path)))
    _override(processor)
    try:
        client = TestClient(app, raise_server_exceptions=False)
        for field in (
            "protected_tokens",
            "content_types",
            "dialog_ids",
            "times",
            "speakers",
            "scene_ids",
            "addressees",
            "relationship_stages",
            "scene_tones",
            "context_notes",
        ):
            response = client.post(
                "/api/v1/translate", json={"texts": ["a"], "dialog_mode": True, field: []}
            )
            assert response.status_code == 422, field
            assert response.json()["detail"] == f"{field} 长度必须与 texts 一致"
        assert not list(tmp_path.glob("*.progress.json"))
    finally:
        _clear_overrides()


def test_translation_resume_conflicts_are_http_409_for_both_routes(tmp_path):
    processor = BatchProcessor(FakePipeline(), Settings(progress_dir=str(tmp_path)))
    _override(processor)
    try:
        client = TestClient(app, raise_server_exceptions=False)
        url = "/api/v1/translate"
        data = {"task_id": "resume"}
        assert client.post(url, json={**data, "texts": ["a"]}).status_code == 200
        assert client.post(url, json={**data, "texts": ["b"]}).status_code == 409
        response = client.post(url + "/file", files={"file": ("input.txt", b"b")}, data=data)
        assert response.status_code == 409
        assert client.get(url + "/task/resume").json()["results"][0]["source"] == "a"
    finally:
        _clear_overrides()


@pytest.fixture
def translation_client(tmp_path):
    options = Settings(
        progress_dir=str(tmp_path), batch_sleep=0, batch_size=2, cluster_enabled=False, rag_top_k=6,
    )
    _override(BatchProcessor(FakePipeline(), options))
    try:
        yield TestClient(app, raise_server_exceptions=False)
    finally:
        _clear_overrides()


@pytest.mark.parametrize("kind", ["json", "csv"])
@pytest.mark.parametrize("explicit", [True, False])
def test_request_overrides_or_inherits_server_defaults(translation_client, tmp_path, kind, explicit):
    options = {"task_id": "settings"}
    if explicit:
        options.update(batch_size=50, rag_top_k=3)
    if kind == "json":
        response = translation_client.post("/api/v1/translate", json={"texts": ["test"], **options})
    else:
        if explicit:
            options["enable_cluster"] = True
        response = translation_client.post(
            "/api/v1/translate/file", data=options, files={"file": ("input.csv", b"source\ntest")}
        )
    assert response.status_code == 200
    state = json.loads((tmp_path / "settings.progress.json").read_text())
    assert state["batch_size"] == (50 if explicit else 2)
    assert state["context"]["rag_top_k"] == (3 if explicit else 6)
    assert state["context"]["enable_cluster"] is (explicit and kind == "csv")


@pytest.mark.parametrize("task", ["  ", "chapter/02", "chapter\\02", "中" * 99, "bad\nname"])
def test_bad_task_names_never_create_unqueryable_jobs(translation_client, task, tmp_path):
    response = translation_client.post("/api/v1/translate", json={"texts": ["a"], "task_id": task})
    assert response.status_code == 422
    assert not list(tmp_path.iterdir())


def test_unicode_task_name_can_be_queried_and_exported(translation_client):
    tid = "试译 第2章"
    response = translation_client.post(
        "/api/v1/translate/file", data={"task_id": tid}, files={"file": ("words.txt", b"hello")}
    )
    assert response.status_code == 200
    csv = translation_client.get(f"/api/v1/translate/task/{tid}/csv")
    assert csv.status_code == 200
    assert "HELLO" in csv.content.decode("utf-8-sig")
    assert "filename*=UTF-8''%E8%AF%95" in csv.headers["content-disposition"]


def test_file_and_query_endpoints_validate_task_name(translation_client):
    response = translation_client.post(
        "/api/v1/translate/file", data={"task_id": "  "}, files={"file": ("words.txt", b"hello")}
    )
    assert response.status_code == 422
    for suffix in ["", "/csv"]:
        response = translation_client.get(f"/api/v1/translate/task/%20%20{suffix}")
        assert response.status_code == 422


def test_nonfinite_time_in_json_is_rejected(translation_client):
    response = translation_client.post(
        "/api/v1/translate", json={"texts": ["welcome"], "times": ["NaN"], "speakers": ["hero"]},
    )
    assert response.status_code == 422


def test_validation_response_never_echoes_customer_text(translation_client):
    response = translation_client.post(
        "/api/v1/translate",
        json={"texts": ["UNPUBLISHED_SCRIPT"], "source_lang": "en", "target_lang": "en"},
    )
    assert response.status_code == 422
    assert "UNPUBLISHED_SCRIPT" not in response.text


@pytest.mark.parametrize("field", ["max_concurrent", "batch_size", "cluster_max_group_size", "rag_top_k"])
def test_zero_runtime_limits_fail_at_startup(field):
    with pytest.raises(ValueError, match=field):
        Settings(_env_file=None, **{field: 0})


@pytest.mark.parametrize(("field", "value"), [
    ("llm_timeout", -1), ("embedding_timeout", float("inf")), ("rag_search_timeout", 0),
    ("batch_sleep", float("nan")), ("batch_sleep", -1), ("llm_max_retries", -2),
    ("rag_dense_prefetch", 0), ("rag_sparse_prefetch", 0), ("rag_ingest_concurrency", -1),
    ("rag_ingest_batch_size", 0), ("cluster_pair_threshold", 1.1), ("cluster_min_coverage", -0.01),
    ("web_search_dense_threshold", 1.01), ("web_search_max_concurrent", 0), ("bocha_timeout", -1),
    ("chat_idle_timeout", 0), ("chat_total_timeout", 0), ("chat_first_token_timeout", -1),
    ("upload_max_rows", -1), ("upload_max_bytes", 0), ("kb_chunk_overlap", -1),
])
def test_invalid_environment_cannot_disable_limits_or_stall_engine(field, value):
    with pytest.raises(ValueError, match=field):
        Settings(_env_file=None, **{field: value})


@pytest.mark.parametrize(("headers", "mode", "expected"), [
    ("dialog_id", None, True), ("对话编号", None, True), ("id", None, False),
    ("id", "true", True), ("dialog_id", "false", False), ("id,time", None, True),
])
def test_file_infers_explicit_dialog_columns_but_respects_plain_id(translation_client, tmp_path, headers, mode, expected):
    payload = f"{headers},source\nD" + (",10" if "," in headers else "") + ",Hello\n"
    options = {"task_id": "dialog"}
    if mode is not None:
        options["dialog_mode"] = mode
    response = translation_client.post(
        "/api/v1/translate/file", data=options, files={"file": ("input.csv", payload.encode())},
    )
    assert response.status_code == 200
    state = json.loads((tmp_path / "dialog.progress.json").read_text())
    assert state["context"]["dialog_mode"] is expected


@pytest.mark.parametrize(("filename", "payload"), [
    ("input.json", b'[{"source":"foo", "protected_tokens":["foo"]}, {"source":"foo"}]'),
    ("input.csv", b'source,protected_tokens\nfoo,"[""foo""]"\nfoo,\n'),
])
def test_file_preserves_per_row_protection_during_dedup(translation_client, tmp_path, filename, payload):
    response = translation_client.post(
        "/api/v1/translate/file", data={"task_id": "tagged"}, files={"file": (filename, payload)}
    )
    assert response.status_code == 200
    assert [row["status"] for row in response.json()["results"]] == ["error", "success"]
    state = json.loads((tmp_path / "tagged.progress.json").read_text())
    assert state["context"]["protected_tokens"] == [["foo"], []]


@pytest.mark.parametrize(("option", "value"), [("upload_max_bytes", 4), ("upload_max_rows", 1)])
def test_file_limits_use_active_processor_configuration(translation_client, tmp_path, option, value):
    processor = app.dependency_overrides[get_batch_processor]()
    setattr(processor.settings, option, value)
    response = translation_client.post(
        "/api/v1/translate/file", files={"file": ("input.txt", b"one\ntwo\n")}
    )
    assert response.status_code == 413
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("body", [
    b'{"texts":["FIRST"],"texts":["LAST"]}',
    b'{"texts":["test"],"protected_tokens":[[""]]}',
    b'{"texts":["test"],"protected_tokens":[[" "]]}',
    br'{"texts":["a\u0000b"]}',
    br'{"texts":["good"], "context_notes":["\udabc"]}',
])
def test_invalid_inline_text_never_creates_a_progress_file(translation_client, tmp_path, body):
    response = translation_client.post("/api/v1/translate", headers={"content-type": "application/json"}, content=body)
    assert response.status_code == 422
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_csv_export_streams_batches_and_keeps_quoted_multiline_cells():
    import csv

    from app.api.translate import export_task_csv
    from app.schemas.translate import BatchTranslateResponse
    row = TranslationResult(source='""引号",原文\n第二行', translation="hello,\nworld", status="success")
    n = 4000
    saved = BatchTranslateResponse(task_id="test", total=n, completed=n, results=[row] * n, progress_pct=100, status="completed")
    processor = SimpleNamespace(get_task_status=lambda _: saved)
    response = await export_task_csv("test", processor)
    blocks = [block async for block in response.body_iterator]
    assert 1 < len(blocks) < 50
    data = b"".join(blocks)
    assert data.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
    assert len(rows) == n and all(r["source"] == row.source and r["translation"] == row.translation for r in rows)


@pytest.mark.parametrize("settings", [
    {"rag_top_k": 11}, {"batch_size": 501}, {"kb_chunk_size": 199},
    {"kb_chunk_size": 200, "kb_chunk_overlap": 200}, {"kb_chunk_size": 200, "kb_chunk_overlap": 300},
])
def test_server_defaults_respect_api_and_document_limits(settings):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(_env_file=None, **settings)
    Settings(_env_file=None, rag_top_k=10, batch_size=500, kb_chunk_size=200, kb_chunk_overlap=199)


@pytest.mark.parametrize("name,values", [
    ("task_id", ("first", "last")), ("enable_web_search", ("false", "true")),
    ("source_lang", ("de", "zh")), ("rag_top_k", ("5", "7")),
    ("file", ("one.txt", "two.txt")),
])
def test_multipart_does_not_silently_choose_the_last_file_or_option(translation_client, tmp_path, name, values):
    files = [(name, (v, b"PRIVATE") if name == "file" else (None, v)) for v in values]
    if name != "file":
        files.append(("file", ("rows.txt", b"PRIVATE")))
    response = translation_client.post("/api/v1/translate/file", files=files)
    assert response.status_code == 422
    assert "PRIVATE" not in response.text
    assert not list(tmp_path.iterdir())


def test_duplicate_search_settings_cannot_be_accepted_as_the_last_value(translation_client, tmp_path):
    response = translation_client.post(
        "/api/v1/translate",
        headers={"Content-Type": "application/json"},
        content=b'{"texts":["PRIVATE"],"enable_web_search":false,"enable_web_search":true}',
    )
    assert response.status_code == 422
    assert "PRIVATE" not in response.text
    assert not list(tmp_path.iterdir())
