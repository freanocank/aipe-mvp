"""RAG 库改名 / 停用 / 删除的 HTTP 契约（MVP 2.0 T5 + T6 + T7）。

注册表逻辑本身在 test_rag_library_lifecycle.py 里覆盖；这里锁定路由层：
响应投影带上 alias/disabled/display_name，删除专项库会一并清 collection，
新上传的全局库也清理 collection，历史接入的全局库保留来源数据。
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI, HTTPException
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


def test_upload_library_resolves_project_languages_before_parsing(tmp_path, monkeypatch):
    from app.api.rag import get_project_resource_manager
    from app.services.project_service import ProjectRegistry, ProjectResourceManager

    registry, service = _install(monkeypatch, tmp_path)
    projects = ProjectResourceManager(ProjectRegistry(tmp_path / "projects"))
    pid, _ = projects.registry.create(name="Japan", source_lang="en", target_lang="ja", qdrant_collection="project")
    calls = []

    async def index(entries, **kwargs):
        calls.append((entries[0].source, entries[0].target, kwargs["source_lang"], kwargs["target_lang"]))
        return len(entries)

    monkeypatch.setattr(service, "index", index, raising=False)
    app.dependency_overrides[get_project_resource_manager] = lambda: projects
    try:
        client = TestClient(app)
        data = {"name": "Adventure", "scope": "special", "project_id": pid, "mode": "sync"}
        files = {"file": ("terms.csv", "zh,en,ja\n月,Moon,月光\n".encode())}
        response = client.post("/api/v1/rag/libraries/upload", data=data, files=files)
        assert response.status_code == 200, response.text
        assert calls == [("Moon", "月光", "en", "ja")]
        assert registry.list()[0].owner_project_id == pid
        bad = client.post(
            "/api/v1/rag/libraries/upload", files=files, data={**data, "source_lang": "zh", "target_lang": "en"}
        )
        assert bad.status_code == 409
        missing = client.post("/api/v1/rag/libraries/upload", files=files, data={**data, "project_id": "missing"})
        assert missing.status_code == 404
        assert len(calls) == 1
    finally:
        app.dependency_overrides.clear()


def _project_graph(tmp_path, monkeypatch):
    from app.api import projects, rag
    from app.services.import_jobs import ImportJobStore
    from app.services.project_service import ProjectRegistry, ProjectResourceManager

    resources = ProjectResourceManager(ProjectRegistry(tmp_path / "projects"))
    owner, _ = resources.registry.create(
        name="Owner", source_lang="zh", target_lang="en",
        qdrant_collection="original", collection_managed=True,
    )
    registry = RAGLibraryRegistry(tmp_path / "libraries.json")
    jobs = ImportJobStore(tmp_path / "jobs")
    for module in (projects, rag):
        monkeypatch.setattr(module, "get_rag_library_registry", lambda: registry)
        monkeypatch.setattr(module, "get_import_job_store", lambda: jobs)
    return resources, owner, registry, jobs


def _add_reader(resources, collection, *, reference=False):
    pid, profile = resources.registry.create(
        name="Reader", source_lang="zh", target_lang="en",
        qdrant_collection="independent" if reference else collection,
    )
    if reference:
        path = profile.profile_dir / "profile.json"
        data = json.loads(path.read_text())
        path.write_text(json.dumps({**data, "reference_qdrant_collection": collection}))
    return pid


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["subscription", "reference", "default"])
async def test_project_removal_checks_shared_libraries_before_deleting_any_collection(
    tmp_path, monkeypatch, kind,
):
    from app.api.projects import delete_project

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)
    first, _ = libraries.prepare("special", "First", owner)
    libraries.save(first)
    shared, _ = libraries.prepare("special", "Shared", owner)
    libraries.save(shared)
    reader = _add_reader(resources, shared.collection if kind != "subscription" else "other",
                         reference=kind == "reference")
    if kind == "subscription":
        resources.registry.update_rag_library_ids(reader, [shared.id])
    before = resources.profile(reader)
    rag = FakeRAGService()
    with pytest.raises(HTTPException) as exc:
        await delete_project(owner, resources, rag)
    assert exc.value.status_code == 409
    assert not rag.deleted
    assert resources.profile(reader) == before
    assert resources.profile(owner).qdrant_collection == "original"
    assert libraries.list() == [first, shared]


@pytest.mark.asyncio
async def test_project_removal_keeps_an_unregistered_other_projects_reference(tmp_path, monkeypatch):
    from app.api.projects import delete_project

    resources, owner, _, _ = _project_graph(tmp_path, monkeypatch)
    reader = _add_reader(resources, "original", reference=True)
    rag = FakeRAGService()
    result = await delete_project(owner, resources, rag)
    assert result.project_deleted and not result.collection_deleted
    assert not rag.deleted
    assert resources.profile(reader).reference_qdrant_collection == "original"


@pytest.mark.asyncio
async def test_managed_default_deletion_holds_the_collection_until_file_cleanup(tmp_path, monkeypatch):
    from app.api.projects import delete_project
    from app.services.import_jobs import ImportJobStore

    resources, owner, _, jobs = _project_graph(tmp_path, monkeypatch)
    competing = ImportJobStore(jobs.root)
    observations = []
    delete = resources.registry.delete

    class ObserveRAG(FakeRAGService):
        async def delete_collection(self, collection):
            observations.append(competing.busy(collection))
            return await super().delete_collection(collection)

    def remove_profile(project_id):
        observations.append(competing.busy("original"))
        return delete(project_id)

    monkeypatch.setattr(resources.registry, "delete", remove_profile)
    assert (await delete_project(owner, resources, ObserveRAG())).collection_deleted
    assert observations == [True, True]
    assert not competing.busy("original")


@pytest.mark.asyncio
@pytest.mark.parametrize("sharing", ["private", "reference", "default"])
async def test_legacy_managed_library_registers_the_correct_owner_in_the_first_write(
    tmp_path, monkeypatch, sharing,
):
    from unittest.mock import AsyncMock

    from app import main
    from app.services import rag_library_service

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)
    if sharing == "reference":
        _add_reader(resources, "original", reference=True)
    if sharing == "default":
        # Older file-managed profiles may still share the same default collection.
        reader = _add_reader(resources, "independent")
        path = resources.profile(reader).profile_dir / "profile.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "qdrant_collection": "original"}))
    service = FakeRAGService()
    service.list_collections = AsyncMock(return_value=[{"name": "original"}])
    monkeypatch.setattr(main, "get_project_registry", lambda: resources.registry)
    monkeypatch.setattr(main, "get_rag_service", lambda: service)
    monkeypatch.setattr(main, "get_rag_library_registry", lambda: libraries)
    monkeypatch.setattr(rag_library_service, "get_rag_library_registry", lambda: libraries)
    writes = []
    write = libraries._write

    def observe(items, **kwargs):
        write(items, **kwargs)
        items = json.loads(libraries.path.read_bytes())["items"]
        writes.append([(lib["scope"], lib.get("owner_project_id")) for lib in items])

    monkeypatch.setattr(libraries, "_write", observe)
    await main._adopt_legacy_project_collections()
    await main._adopt_legacy_project_collections()
    expected = ("special", owner) if sharing == "private" else ("global", None)
    assert writes == [[expected]]


@pytest.mark.asyncio
async def test_project_removal_prevents_subscribing_to_a_disappearing_library(tmp_path, monkeypatch):
    from app.api.projects import delete_project, update_project_rag_libraries
    from app.schemas.projects import ProjectRagLibrariesUpdate

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)
    library, _ = libraries.prepare("special", "Story", owner)
    libraries.save(library)
    reader = _add_reader(resources, "independent")
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowDeletion(FakeRAGService):
        async def delete_collection(self, collection):
            entered.set()
            await release.wait()
            return await super().delete_collection(collection)

    removal = asyncio.create_task(delete_project(owner, resources, SlowDeletion()))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        with pytest.raises(HTTPException) as conflict:
            await update_project_rag_libraries(
                reader, ProjectRagLibrariesUpdate(library_ids=[library.id]), resources
            )
        assert conflict.value.status_code == 409
    finally:
        release.set()
        result = await removal
    assert result.project_deleted and result.collection_deleted
    assert libraries.list() == []
    assert library.id not in (resources.profile(reader).rag_library_ids or [])


async def _new_library(resources, owner, service):
    from app.api import rag
    from app.schemas.rag import RAGLibraryUploadResponse

    api = FastAPI()
    api.include_router(rag.router)
    api.dependency_overrides[rag.get_project_resource_manager] = lambda: resources
    api.dependency_overrides[rag.get_rag_service] = lambda: service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        response = await client.post(
            "/rag/libraries/upload",
            data={"scope": "special", "name": "New", "project_id": owner, "mode": "sync"},
            files={"file": ("sample.csv", "zh,en\n月,Moon\n".encode())},
        )
    assert response.status_code == 200, response.text
    return RAGLibraryUploadResponse.model_validate(response.json())


@pytest.mark.asyncio
async def test_project_removal_waits_for_first_synchronous_library_registration(tmp_path, monkeypatch):
    from app.api.projects import delete_project

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowIndex(FakeRAGService):
        async def index(self, entries, **kwargs):
            entered.set()
            await release.wait()
            return len(entries)

    service = SlowIndex()
    upload = asyncio.create_task(_new_library(resources, owner, service))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert not libraries.list()
        with pytest.raises(HTTPException) as conflict:
            await delete_project(owner, resources, service)
        assert conflict.value.status_code == 409
        assert not service.deleted
    finally:
        release.set()
        await upload
    library, = libraries.list()
    assert (await delete_project(owner, resources, service)).project_deleted
    assert sorted(service.deleted) == sorted([library.collection, "original"])
    assert not libraries.list()


@pytest.mark.asyncio
async def test_library_upload_uses_one_owner_for_equivalent_project_paths(tmp_path, monkeypatch):
    from app.api.projects import delete_project

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)

    class Index(FakeRAGService):
        async def index(self, entries, **kwargs):
            return len(entries)

    service = Index()
    first = await _new_library(resources, f"./{owner}/", service)
    second = await _new_library(resources, owner, service)
    assert first.library.owner_project_id == owner
    assert first.library.id == second.library.id
    assert len(libraries.list()) == 1
    assert (await delete_project(owner, resources, service)).project_deleted
    assert not libraries.list()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["upload", "rename", "delete"])
async def test_library_mutation_succeeds_if_only_the_vector_summary_is_unavailable(
    tmp_path, monkeypatch, operation,
):
    from app.api.rag import delete_rag_library, update_rag_library
    from app.schemas.rag import RAGLibraryUpdateRequest

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)

    class SummaryOffline(FakeRAGService):
        async def list_collections(self):
            raise ConnectionError("collection stats unavailable")

        async def index(self, entries, **kwargs):
            return len(entries)

    service = SummaryOffline()
    if operation == "upload":
        response = await _new_library(resources, owner, service)
        assert response.indexed == 1
        assert response.library.status == "unknown"
        assert [item.id for item in libraries.list()] == [response.library.id]
        return
    library_id = _seed(libraries, "special", "Story")
    if operation == "rename":
        result = await update_rag_library(library_id, RAGLibraryUpdateRequest(alias="Next"), service)
        library, = result.special_libraries
        assert library.status == "unknown" and library.display_name == "Next"
    else:
        result = await delete_rag_library(library_id, service, resources)
        assert result.special_libraries == []
        assert service.deleted == [f"rag_{library_id}"]


@pytest.mark.asyncio
async def test_create_project_does_not_require_a_second_remote_read_after_publishing(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from app.api.projects import create_project
    from app.schemas.projects import ProjectCreateRequest

    resources, _, _, _ = _project_graph(tmp_path, monkeypatch)
    service = FakeRAGService()
    existing = {"name": "ready", "compatible": True, "points_count": 19}
    service.list_collections = AsyncMock(side_effect=[[existing], ConnectionError("stats unavailable")])
    result = await create_project(
        ProjectCreateRequest(name="One", qdrant_collection="ready", target_lang="en"), resources, service,
    )
    assert result.collection_exists and result.collection_points == 19
    assert resources.profile(result.id).name == "One"
    service.list_collections.assert_awaited_once()


def test_duplicate_library_alias_reports_a_conflict_and_keeps_original_name(monkeypatch, tmp_path):
    registry, _ = _install(monkeypatch, tmp_path)
    _seed(registry, "global", "First")
    second = _seed(registry, "global", "Second")
    try:
        response = _client().patch(f"/api/v1/rag/libraries/{second}", json={"alias": "FIRST"})
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "rag_library_conflict"
    finally:
        app.dependency_overrides.clear()
    assert registry.resolve("global", second).display_name == "Second"


@pytest.mark.parametrize("alias", ["x" * 101, "x\x00y"])
def test_invalid_library_alias_fails_validation_before_the_registry_is_modified(
    monkeypatch, tmp_path, alias,
):
    registry, _ = _install(monkeypatch, tmp_path)
    item = _seed(registry, "global", "First")
    try:
        response = _client().patch(f"/api/v1/rag/libraries/{item}", json={"alias": alias})
        assert response.status_code == 422
    finally:
        app.dependency_overrides.clear()
    assert registry.resolve("global", item).display_name == "First"


@pytest.mark.parametrize("disabled", [None, "first", "second", "both"])
def test_legacy_global_summary_matches_the_default_search_target(tmp_path, monkeypatch, disabled):
    registry, _ = _install(monkeypatch, tmp_path)
    first = _seed(registry, "global", "Zulu")
    second = _seed(registry, "global", "Alpha")
    if disabled in ("both", "first"):
        registry.update(first, disabled=True)
    if disabled in ("both", "second"):
        registry.update(second, disabled=True)
    try:
        response = _client().get("/api/v1/rag/libraries")
        assert response.status_code == 200
    finally:
        app.dependency_overrides.clear()
    data = response.json()
    assert [item["id"] for item in data["global_libraries"]] == [second, first]
    if disabled == "both":
        assert data["global_library"] is None
    else:
        assert data["global_library"]["id"] == registry.resolve("global").id


@pytest.mark.asyncio
async def test_invalid_subscriptions_do_not_leave_one_lock_per_unknown_id(tmp_path, monkeypatch):
    from app.api.projects import update_project_rag_libraries
    from app.schemas.projects import ProjectRagLibrariesUpdate

    resources, owner, _, jobs = _project_graph(tmp_path, monkeypatch)
    update = ProjectRagLibrariesUpdate(library_ids=[f"missing-{i}" for i in range(24)])
    with pytest.raises(HTTPException) as invalid:
        await update_project_rag_libraries(owner, update, resources)
    assert invalid.value.status_code == 400
    assert not list(jobs.root.glob("*.lock"))
    assert not resources.profile(owner).rag_library_ids


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["create", "sync", "async"])
async def test_retired_collection_cannot_be_rebound_or_receive_unsearchable_imports(
    tmp_path, monkeypatch, operation,
):
    from app.api import projects, rag
    from app.schemas.projects import ProjectCreateRequest

    resources, _, libraries, jobs = _project_graph(tmp_path, monkeypatch)
    library, _ = libraries.register_collection(name="Historical", collection="historical")
    libraries.delete(library.id)
    service = FakeRAGService()
    writes = []

    async def index(entries, **kwargs):
        writes.append(kwargs["collection"])
        return len(entries)

    monkeypatch.setattr(service, "index", index, raising=False)
    api = FastAPI()
    api.include_router(projects.router)
    api.include_router(rag.router)
    api.dependency_overrides[rag.get_project_resource_manager] = lambda: resources
    api.dependency_overrides[rag.get_rag_service] = lambda: service
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://test") as client:
        if operation == "create":
            request = ProjectCreateRequest(name="Reader", qdrant_collection="historical", target_lang="en")
            response = await client.post("/projects", json=request.model_dump())
        else:
            response = await client.post(
                "/rag/corpus/upload",
                data={"collection": "historical", "mode": operation},
                files={"file": ("sample.csv", "zh,en\n月,Moon\n".encode())},
            )
            if response.status_code == 202:
                await asyncio.gather(*tuple(rag._background_imports))
    assert response.status_code == 409, response.text
    assert not jobs.list(collection="historical")
    assert not jobs.busy("historical")
    assert not writes
    assert len(resources.registry.list()) == 1


@pytest.mark.asyncio
async def test_project_creation_cannot_bind_a_collection_being_removed(tmp_path, monkeypatch):
    from app.api.projects import create_project, delete_project
    from app.schemas.projects import ProjectCreateRequest

    resources, owner, libraries, _ = _project_graph(tmp_path, monkeypatch)
    library, _ = libraries.prepare("special", "Disappearing", owner)
    libraries.save(library)
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowDeletion(FakeRAGService):
        async def delete_collection(self, collection):
            entered.set()
            await release.wait()
            return await super().delete_collection(collection)

    service = SlowDeletion()
    removal = asyncio.create_task(delete_project(owner, resources, service))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        request = ProjectCreateRequest(name="Late reader", target_lang="en", qdrant_collection=library.collection)
        with pytest.raises(HTTPException) as conflict:
            await create_project(request, resources, service)
        assert conflict.value.status_code == 409
    finally:
        release.set()
        assert (await removal).project_deleted
    assert not resources.registry.list()
