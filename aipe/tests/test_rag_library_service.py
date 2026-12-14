import pytest

from app.services.rag_library_service import (
    RAGLibraryError,
    RAGLibraryRegistry,
)


def test_registry_supports_multiple_named_global_libraries(tmp_path):
    """global 不再是单例：名字不同就是两个库，同名才是「追加」。

    旧行为是只留一个 global，第二次上传只是给它改名——用户没法拥有多个具名库，
    也就没法在项目里挑「只加载哪一个」。
    """
    path = tmp_path / "rag_libraries.json"
    registry = RAGLibraryRegistry(path)

    first, existed = registry.prepare("global", "公司通用库")
    assert existed is False
    registry.save(first)

    second, existed = registry.prepare("global", "全局中英语料")
    assert existed is False
    assert second.id != first.id
    assert second.collection != first.collection
    registry.save(second)

    # 同名再来一次是复用（追加语料的语义），不是新建
    again, existed = registry.prepare("global", "公司通用库")
    assert existed is True
    assert again.id == first.id

    reloaded = RAGLibraryRegistry(path)
    assert len([item for item in reloaded.list() if item.scope == "global"]) == 2
    # 给了 id 就要认 id，否则永远只命中第一个
    assert reloaded.resolve("global", second.id) == second
    # 不带 id 时兜底取第一个，且顺序稳定（原地更新，不随保存历史漂移）
    assert reloaded.resolve("global") == first


def test_register_collection_adopts_an_existing_collection(tmp_path):
    """把历史项目私有 collection 纳管成库：沿用原 collection，数据不用搬。"""
    registry = RAGLibraryRegistry(tmp_path / "rag_libraries.json")

    library, existed = registry.register_collection(
        name="HW Game_AIPE Test", collection="langlobal_2d59fd87457c"
    )
    assert existed is False
    assert library.collection == "langlobal_2d59fd87457c"

    # 幂等：同一个 collection 再纳管一次不会多出一条，也不覆盖原名
    again, existed = registry.register_collection(
        name="换个名字", collection="langlobal_2d59fd87457c"
    )
    assert existed is True
    assert again.id == library.id
    assert again.name == "HW Game_AIPE Test"
    assert len(registry.list()) == 1


def test_register_collection_rejects_empty_collection(tmp_path):
    registry = RAGLibraryRegistry(tmp_path / "rag_libraries.json")
    with pytest.raises(RAGLibraryError):
        registry.register_collection(name="空", collection="   ")


def test_registry_supports_multiple_named_special_libraries(tmp_path):
    registry = RAGLibraryRegistry(tmp_path / "rag_libraries.json")
    combat, _ = registry.prepare("special", "战斗文本")
    registry.save(combat)
    ui, _ = registry.prepare("special", "UI 文本")
    registry.save(ui)

    existing_combat, existed = registry.prepare("special", "战斗文本")
    assert existed is True
    assert existing_combat == combat
    assert registry.resolve("special", ui.id) == ui
    assert {item.name for item in registry.list()} == {"战斗文本", "UI 文本"}
