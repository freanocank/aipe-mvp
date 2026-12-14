"""RAG 库改名 / 停用 / 删除的 HTTP 契约（MVP 2.0 T5 + T6 + T7）。

注册表逻辑本身在 test_rag_library_lifecycle.py 里覆盖；这里锁定路由层：
响应投影带上 alias/disabled/display_name，删除专项库会一并清 collection，
新上传的全局库也清理 collection，历史接入的全局库保留来源数据。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.rag import get_rag_service
from app.main import app
from app.services.rag_library_service import RAGLibraryRegistry


class FakeRAGService:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    async def list_collections(self) -> list[dict]:
        return []

    async def delete_collection(self, collection: str) -> bool:
        self.deleted.append(collection)
        return True


def _install(monkeypatch, tmp_path):
    registry = RAGLibraryRegistry(tmp_path / "libraries.json")
    service = FakeRAGService()
    monkeypatch.setattr("app.api.rag.get_rag_library_registry", lambda: registry)
    app.dependency_overrides[get_rag_service] = lambda: service
    return registry, service


def _seed(registry: RAGLibraryRegistry, scope: str, name: str) -> str:
    library, existing = registry.prepare(scope, name)
    assert existing is False
    registry.save(library)
    return library.id


def _client():
    return TestClient(app)


def test_patch_renames_and_disables_a_library(monkeypatch, tmp_path):
    registry, _ = _install(monkeypatch, tmp_path)
    library_id = _seed(registry, "special", "道具库")
    try:
        with _client() as client:
            renamed = client.patch(f"/api/v1/rag/libraries/{library_id}", json={"alias": "道具表 v2"})
            assert renamed.status_code == 200, renamed.text
            library = renamed.json()["special_libraries"][0]
            assert library["alias"] == "道具表 v2"
            assert library["display_name"] == "道具表 v2"
            assert library["disabled"] is False

            disabled = client.patch(f"/api/v1/rag/libraries/{library_id}", json={"disabled": True})
            assert disabled.status_code == 200, disabled.text
            assert disabled.json()["special_libraries"][0]["disabled"] is True
    finally:
        app.dependency_overrides.clear()


def test_patch_reports_a_missing_library(monkeypatch, tmp_path):
    _install(monkeypatch, tmp_path)
    try:
        with _client() as client:
            response = client.patch("/api/v1/rag/libraries/nope", json={"alias": "x"})
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "rag_library_not_found"


def test_delete_special_library_also_drops_its_collection(monkeypatch, tmp_path):
    registry, service = _install(monkeypatch, tmp_path)
    library_id = _seed(registry, "special", "待删库")
    try:
        with _client() as client:
            response = client.delete(f"/api/v1/rag/libraries/{library_id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["special_libraries"] == []
    assert len(service.deleted) == 1


def test_delete_uploaded_global_library_drops_its_collection(monkeypatch, tmp_path):
    registry, service = _install(monkeypatch, tmp_path)
    library_id = _seed(registry, "global", "全局库")
    try:
        with _client() as client:
            response = client.delete(f"/api/v1/rag/libraries/{library_id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["global_library"] is None
    assert service.deleted == [f"rag_{library_id}"]


def test_delete_adopted_global_library_keeps_its_source_collection(monkeypatch, tmp_path):
    registry, service = _install(monkeypatch, tmp_path)
    library, _ = registry.register_collection(name="历史共享库", collection="legacy_source")
    try:
        with _client() as client:
            response = client.delete(f"/api/v1/rag/libraries/{library.id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["global_library"] is None
    assert service.deleted == []


def test_failed_global_collection_delete_keeps_registration_for_retry(monkeypatch, tmp_path):
    registry, service = _install(monkeypatch, tmp_path)
    library_id = _seed(registry, "global", "重试删除库")

    async def storage_failure(_collection):
        raise RuntimeError("Qdrant unavailable")

    monkeypatch.setattr(service, "delete_collection", storage_failure)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.delete(f"/api/v1/rag/libraries/{library_id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 500
    assert [item.id for item in registry.list()] == [library_id]
