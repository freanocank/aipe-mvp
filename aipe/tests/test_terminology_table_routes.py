"""多术语表的 HTTP 契约（MVP 2.0 T3）。

服务层逻辑在 test_multi_glossary_tables.py 覆盖；这里锁定路由：
上传第二张表不再覆盖第一张，且两张表都能被读出来。
"""

from __future__ import annotations

import csv
import io

from fastapi.testclient import TestClient

from app.main import app
from app.services.project_service import (
    ProjectRegistry,
    ProjectResourceManager,
    get_project_resource_manager,
)


def _install(monkeypatch, tmp_path):
    projects_dir = tmp_path / "projects"
    registry = ProjectRegistry(projects_dir)
    project_id, _ = registry.create(
        name="Table Routes",
        source_lang="zh",
        target_lang="en",
        qdrant_collection="table_routes",
    )
    resources = ProjectResourceManager(registry)
    # 这是 FastAPI 依赖，必须走 dependency_overrides 才生效。
    app.dependency_overrides[get_project_resource_manager] = lambda: resources
    return resources, project_id


def _csv(*pairs) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["source", "en"])
    writer.writerows(pairs)
    return stream.getvalue().encode()


def teardown_function() -> None:
    app.dependency_overrides.clear()


def _upload(client, project_id: str, alias: str, payload: bytes):
    return client.post(
        f"/api/v1/terminology/tables/upload?project_id={project_id}&alias={alias}",
        files={"file": (f"{alias}.csv", payload, "text/csv")},
    )


def test_second_table_does_not_replace_the_first(monkeypatch, tmp_path):
    _, project_id = _install(monkeypatch, tmp_path)
    with TestClient(app) as client:
        first = _upload(client, project_id, "项目大库", _csv(("明月", "Bright Moon")))
        assert first.status_code == 200, first.text

        second = _upload(client, project_id, "本批次", _csv(("道具", "Item")))
        assert second.status_code == 200, second.text

        aliases = {item["alias"] for item in second.json()["tables"]}
        assert aliases == {"项目大库", "本批次"}

        listed = client.get(f"/api/v1/terminology/tables?project_id={project_id}")
        assert listed.status_code == 200, listed.text
        assert {item["alias"] for item in listed.json()["tables"]} == aliases


def test_same_source_may_differ_across_tables(monkeypatch, tmp_path):
    resources, project_id = _install(monkeypatch, tmp_path)
    with TestClient(app) as client:
        _upload(client, project_id, "通用库", _csv(("月", "Moon")))
        _upload(client, project_id, "道具库", _csv(("月", "Luna")))

    variants = {
        item["translations"]["en"]
        for item in resources.multilingual_terminology(project_id)
        if item["source"] == "月"
    }
    assert variants == {"Moon", "Luna"}


def test_duplicate_within_one_table_preserves_both_variants(monkeypatch, tmp_path):
    _, project_id = _install(monkeypatch, tmp_path)
    with TestClient(app) as client:
        response = _upload(client, project_id, "坏表", _csv(("月", "Moon"), ("月", "Luna")))

    assert response.status_code == 200
    assert response.json()["tables"][0]["total"] == 2


def test_delete_removes_only_the_named_table(monkeypatch, tmp_path):
    _, project_id = _install(monkeypatch, tmp_path)
    with TestClient(app) as client:
        _upload(client, project_id, "保留", _csv(("明月", "Bright Moon")))
        _upload(client, project_id, "误传", _csv(("错字", "Typo")))

        deleted = client.delete(f"/api/v1/terminology/tables/误传?project_id={project_id}")
        assert deleted.status_code == 200, deleted.text
        assert [item["alias"] for item in deleted.json()["tables"]] == ["保留"]

        missing = client.delete(f"/api/v1/terminology/tables/误传?project_id={project_id}")
        assert missing.status_code == 404
