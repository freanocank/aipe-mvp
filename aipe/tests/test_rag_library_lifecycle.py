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
