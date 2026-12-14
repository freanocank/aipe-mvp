from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.projects import router
from app.services.project_service import (
    ProjectNameConflict,
    ProjectRegistry,
    get_project_resource_manager,
)
from app.services.rag_service import get_rag_service


def test_duplicate_projects_return_409_and_keep_the_original(tmp_path):
    registry = ProjectRegistry(tmp_path)

    class Rag:
        async def list_collections(self):
            return []

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_project_resource_manager] = lambda: SimpleNamespace(
        registry=registry, terminology=lambda _: SimpleNamespace(entries=[]),
    )
    app.dependency_overrides[get_rag_service] = Rag
    with TestClient(app) as client:
        first = client.post("/projects", json={"name": "创神 Alpha", "source_lang": "en", "target_lang": "tr"})
        assert first.status_code == 201, first.text
        duplicate = client.post("/projects", json={"name": "  创神 ALPHA  ", "source_lang": "en", "target_lang": "de"})
        assert duplicate.status_code == 409, duplicate.text
        assert duplicate.json()["detail"] == {
            "code": "project_name_conflict", "message": "项目名称已存在，请更换名称后重试",
        }
        projects = client.get("/projects").json()["items"]
        assert [(p["id"], p["target_lang"]) for p in projects] == [(first.json()["id"], "tr")]
        assert client.post("/projects", json={"name": "创神 Beta", "source_lang": "en", "target_lang": "de"}).status_code == 201


def test_parallel_requests_cannot_create_two_projects_with_same_name(tmp_path):
    def create(index):
        try:
            ProjectRegistry(tmp_path).create(name="Same name", source_lang="en", target_lang="tr",
                                              qdrant_collection=f"fixture_{index}")
        except ProjectNameConflict:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as workers:
        assert list(workers.map(create, range(8))).count(True) == 1
    assert len(ProjectRegistry(tmp_path).list()) == 1
