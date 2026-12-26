"""RAG 库注册表的别名 / 停用 / 删除能力（MVP 2.0 T5 + T6 + T7）。

此前一个专项库一旦创建就**无法改名也无法删除**：改名会被当成新库，删除则完全没有入口。
这些用例锁定新增的三项能力，以及旧注册表 JSON 的向后兼容读取。
"""

from __future__ import annotations

import json

import pytest

from app.services.rag_library_service import RAGLibraryError, RAGLibraryRegistry


def _registry(tmp_path) -> RAGLibraryRegistry:
    return RAGLibraryRegistry(tmp_path / "libraries.json")


def _created(registry: RAGLibraryRegistry, scope: str, name: str):
    library, existing = registry.prepare(scope, name)
    assert existing is False
    registry.save(library)
    return library


def test_update_renames_a_special_library_in_place(tmp_path):
    registry = _registry(tmp_path)
    library = _created(registry, "special", "道具术语库")

    updated = registry.update(library.id, alias="道具表（第二版）")

    assert updated.id == library.id
    assert updated.alias == "道具表（第二版）"
    assert updated.display_name == "道具表（第二版）"
    # 改名不再新建一个库。
    items = registry.list()
    assert len(items) == 1
    assert items[0].collection == library.collection


def test_update_rejects_an_empty_or_overlong_alias(tmp_path):
    registry = _registry(tmp_path)
    library = _created(registry, "special", "对话库")

    with pytest.raises(RAGLibraryError):
        registry.update(library.id, alias="   ")
    with pytest.raises(RAGLibraryError):
        registry.update(library.id, alias="x" * 101)
    with pytest.raises(RAGLibraryError):
        registry.update("missing-id", alias="随便")


def test_disable_and_reenable_keep_the_record(tmp_path):
    registry = _registry(tmp_path)
    library = _created(registry, "special", "UI 库")

    disabled = registry.update(library.id, disabled=True)
    assert disabled.disabled is True
    assert registry.disabled_collections() == {library.collection}

    # 停用只影响检索开关，记录与 collection 都还在。
    assert len(registry.list()) == 1

    enabled = registry.update(library.id, disabled=False)
    assert enabled.disabled is False
    assert registry.disabled_collections() == set()


def test_delete_removes_the_record_and_returns_it(tmp_path):
    registry = _registry(tmp_path)
    library = _created(registry, "special", "待删库")

    removed = registry.delete(library.id)

    assert removed.collection == library.collection
    assert registry.list() == []
    with pytest.raises(RAGLibraryError):
        registry.delete(library.id)


def test_disabled_collections_can_be_scoped(tmp_path):
    registry = _registry(tmp_path)
    special = _created(registry, "special", "专项库")
    global_library, _ = registry.prepare("global", "全局库")
    registry.save(global_library)
    registry.update(special.id, disabled=True)

    assert registry.disabled_collections("special") == {special.collection}
    assert registry.disabled_collections("global") == set()


def test_legacy_registry_json_still_loads(tmp_path):
    """旧文件没有 alias / disabled 字段，读取时必须回落到默认值。"""

    path = tmp_path / "libraries.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "items": [
                    {
                        "id": "special_legacy",
                        "name": "旧库",
                        "scope": "special",
                        "collection": "rag_special_legacy",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    items = RAGLibraryRegistry(path).list()

    assert len(items) == 1
    assert items[0].disabled is False
    assert items[0].alias is None
    assert items[0].display_name == "旧库"


def test_upload_by_renamed_project_library_name_appends(tmp_path):
    registry = _registry(tmp_path)
    library, _ = registry.prepare("special", "旧名", "project-one")
    registry.save(library)
    registry.update(library.id, alias="新名")
    existing, existed = registry.prepare("special", "新名", "project-one")
    assert existed and existing.id == library.id
    other, existed = registry.prepare("special", "新名", "project-two")
    assert not existed and other.id != library.id


@pytest.mark.parametrize("action", ["disabled", "deleted"])
def test_inactive_library_cannot_reenter_pipeline_via_fallback_or_override(tmp_path, monkeypatch, action):
    from app.services.rag_library_service import resolve_collections
    from tests.pipeline_fakes import make_pipeline

    registry = _registry(tmp_path)
    library = _created(registry, "special", "月光")
    monkeypatch.setattr("app.services.rag_library_service.get_rag_library_registry", lambda: registry)
    if action == "disabled":
        registry.update(library.id, disabled=True)
    else:
        registry.delete(library.id)
    assert resolve_collections(None, library.collection) == []
    assert resolve_collections([library.id], library.collection) == []
    pipe, _, rag, _ = make_pipeline()
    rag.collection = library.collection
    for value in (None, library.collection):
        assert not pipe._resolve_project(None, value, source_lang=None, target_lang=None).rag_collections
    assert resolve_collections(None, "unregistered") == ["unregistered"]


def test_group_and_alias_updates_must_not_create_ambiguous_library_names(tmp_path):
    registry = _registry(tmp_path)
    one = _created(registry, "global", "Main")
    two = _created(registry, "global", "Two")
    with pytest.raises(RAGLibraryError):
        registry.update(two.id, alias=" MAIN  ")
    assert registry.prepare("global", "Main") == (one, True)
    assert registry.prepare("global", "Two") == (two, True)


def test_late_library_registration_cannot_undo_an_edit_or_delete(tmp_path):
    registry = _registry(tmp_path)
    pending = _created(registry, "special", "Items")
    updated = registry.update(pending.id, alias="Equipment", disabled=True)
    registry.save(pending)
    assert registry.list() == [updated]
    registry.delete(pending.id)
    with pytest.raises(RAGLibraryError):
        registry.save(pending)
    assert registry.list() == []


def test_global_read_prefers_first_active_library(tmp_path):
    registry = _registry(tmp_path)
    first = _created(registry, "global", "Main")
    second = _created(registry, "global", "Items")
    registry.update(first.id, disabled=True)
    assert registry.resolve("global") == second


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["none", "one", "two"])
async def test_knowledge_project_search_uses_same_library_selection(tmp_path, monkeypatch, selection):
    from types import SimpleNamespace

    from app.api.knowledge_base import search_knowledge_bases
    from app.schemas.knowledge_base import KnowledgeSearchRequest
    from app.schemas.rag import RAGSearchResult
    from app.services.rag_service import RAGService

    registry = _registry(tmp_path)
    first = _created(registry, "special", "First")
    second = _created(registry, "global", "Second")
    inactive = _created(registry, "special", "Old")
    registry.update(inactive.id, disabled=True)
    monkeypatch.setattr("app.services.rag_library_service.get_rag_library_registry", lambda: registry)
    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: None)
    selected = {"none": [], "one": [first], "two": [first, second]}[selection]
    profile = SimpleNamespace(
        qdrant_collection="unused", rag_library_ids=[lib.id for lib in [inactive, *selected]],
        source_lang="zh", target_lang="ja", target_langs=("ja",),
    )
    calls = []

    class Service:
        search_collections = RAGService.search_collections

        async def search(self, query, *, collection, source_lang, target_lang, **kw):
            calls.append((collection, source_lang, target_lang))
            return [RAGSearchResult(source=query, target=collection, score=1)]

    result = await search_knowledge_bases(
        KnowledgeSearchRequest(query="月", kb_scopes=["project_rag"], project_id="demo"),
        svc=Service(), projects=SimpleNamespace(profile=lambda _: profile),
    )
    assert calls == [(library.collection, "zh", "ja") for library in selected]
    assert [row.target for row in result.results_by_scope["project_rag"]] == [lib.collection for lib in selected]


@pytest.mark.parametrize("mutation", [
    {"disabled": 0}, {"alias": ["text"]}, {"owner_project_id": ["owner"]}, {"scope": "unexpected"},
    {"collection": "wrong\x00name"}, {"name": "\ud800"}, {"alias": 123},
])
def test_malformed_library_is_rejected_before_another_write(tmp_path, mutation):
    registry = _registry(tmp_path)
    name = _created(registry, "global", "Main").id
    data = json.loads(registry.path.read_bytes())
    data["items"][0].update(mutation)
    before = json.dumps(data).encode()
    registry.path.write_bytes(before)
    with pytest.raises(RAGLibraryError):
        registry.update(name, disabled=True)
    assert registry.path.read_bytes() == before


@pytest.mark.parametrize("bad", [
    '{}', '{"items":{}}', '{"items":[],"items":[]}', '{"items":[],"version":2}',
    '{"version":true,"items":[]}', '{"items":[],"deleted_collections":[""]}',
])
def test_malformed_library_envelope_cannot_be_treated_as_an_empty_registry(tmp_path, bad):
    registry = _registry(tmp_path)
    registry.path.write_text(bad)
    with pytest.raises(RAGLibraryError):
        registry.register_collection(collection="new", name="Main")
    assert registry.path.read_text() == bad


@pytest.mark.parametrize("mutation", ["duplicate_collection", "also_deleted"])
def test_library_collection_is_bound_exactly_once(tmp_path, mutation):
    registry = _registry(tmp_path)
    library = _created(registry, "global", "Main")
    data = json.loads(registry.path.read_bytes())
    if mutation == "also_deleted":
        data["deleted_collections"] = [library.collection]
    else:
        data["items"].append({**data["items"][0], "id": "other", "name": "Second"})
    registry.path.write_text(json.dumps(data))
    with pytest.raises(RAGLibraryError):
        registry.snapshot()


def test_legacy_adoption_never_revives_a_deleted_collection_or_hides_another_library(tmp_path):
    registry = _registry(tmp_path)
    original = _created(registry, "global", "Demo")
    other, existed = registry.register_collection(name=" DEMO ", collection="another")
    assert not existed and other.display_name.casefold() != original.display_name.casefold()
    assert registry.prepare("global", other.display_name) == (other, True)
    assert registry.prepare("global", "Demo") == (original, True)
    registry.delete(other.id)
    with pytest.raises(RAGLibraryError):
        registry.register_collection(name="late", collection="another")
    assert registry.list() == [original]


@pytest.mark.parametrize("field", ["name", "alias", "collection"])
def test_invalid_library_write_keeps_good_registry_readable(tmp_path, field):
    registry = _registry(tmp_path)
    original = _created(registry, "global", "Main")
    before = registry.path.read_bytes()
    with pytest.raises(RAGLibraryError):
        if field == "name":
            registry.save(registry.prepare("global", "M\x00ain")[0])
        elif field == "alias":
            registry.update(original.id, alias="bad\x00alias")
        else:
            registry.register_collection(name="Other", collection="bad\x00collection")
    assert registry.list() == [original]
    assert registry.path.read_bytes() == before


def test_claim_preserves_distinct_names_in_the_project_scope(tmp_path):
    registry = _registry(tmp_path)
    owner = "game/zh-en"
    kept, _ = registry.prepare("special", "Story", owner)
    registry.save(kept)
    moved, _ = registry.register_collection(name="story", collection="historical")
    registry.claim_project_collection(moved.collection, owner)
    claimed = registry.resolve("special", moved.id)
    assert claimed.owner_project_id == owner
    assert claimed.display_name.casefold() != kept.display_name.casefold()
    assert registry.prepare("special", claimed.display_name, owner) == (claimed, True)
