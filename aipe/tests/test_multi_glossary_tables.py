"""多术语表并存（MVP 2.0 T3）。

修复前一个项目只有一张术语表：第二次上传会**原子替换**掉第一张，
而且条目级去重键只有 ``source``，所以"同一原文在不同语境下译法不同"根本无法表达。
真实项目需要"大库 + 本批次小库"并用，因此这里锁定：

1. 多张表可以并存，互不覆盖；
2. **跨表**允许同一 source 有不同译法，全部保留；
3. 同一张表内部的不同译法保留为语境变体；
4. 删表可撤回误导入，且不影响其它表；
5. 旧版单表项目（只有 profile.terminology）继续读得到。
"""

from __future__ import annotations

import json

import pytest

from app.services.project_service import (
    ProjectProfileError,
    ProjectRegistry,
    ProjectResourceManager,
)


def _setup(tmp_path):
    projects_dir = tmp_path / "projects"
    registry = ProjectRegistry(projects_dir)
    project_id, _ = registry.create(
        name="Glossary Project",
        source_lang="zh",
        target_lang="en",
        qdrant_collection="glossary_project",
    )
    return projects_dir, registry, ProjectResourceManager(registry), project_id


def _entries(*pairs, category=None):
    items = [{"source": source, "translations": {"en": target}} for source, target in pairs]
    if category:
        for item in items:
            item["category"] = category
    return items


def test_two_tables_coexist_without_overwriting(tmp_path):
    _, _, resources, project_id = _setup(tmp_path)

    resources.add_terminology_table(project_id, "项目大库", _entries(("明月", "Bright Moon")))
    resources.add_terminology_table(project_id, "本批次小库", _entries(("道具", "Item")))

    tables = resources.terminology_tables(project_id)
    assert sorted(item["alias"] for item in tables) == ["本批次小库", "项目大库"]
    # 第一张表没有被第二次上传覆盖。
    assert {item["source"] for item in resources.multilingual_terminology(project_id)} == {
        "明月",
        "道具",
    }


def test_same_source_may_differ_across_tables(tmp_path):
    """乔敏的原话：重复有时是合法的——"翻译可能不一样，用的位置不一样"。"""

    _, _, resources, project_id = _setup(tmp_path)

    resources.add_terminology_table(project_id, "通用库", _entries(("月", "Moon")))
    resources.add_terminology_table(project_id, "道具库", _entries(("月", "Luna")))

    merged = resources.multilingual_terminology(project_id)
    variants = {item["translations"]["en"] for item in merged if item["source"] == "月"}
    assert variants == {"Moon", "Luna"}
    # 每条都带着来源表，界面才能并列举出让人判断语境。
    assert {item["table"] for item in merged if item["source"] == "月"} == {"通用库", "道具库"}


def test_duplicate_source_inside_one_table_preserves_variants(tmp_path):
    _, _, resources, project_id = _setup(tmp_path)
    resources.add_terminology_table(project_id, "语境变体", _entries(("月", "Moon"), ("月", "Luna")))
    assert {item["translations"]["en"] for item in resources.multilingual_terminology(project_id)} == {"Moon", "Luna"}


def test_removing_a_table_leaves_the_others_alone(tmp_path):
    _, _, resources, project_id = _setup(tmp_path)

    resources.add_terminology_table(project_id, "保留库", _entries(("明月", "Bright Moon")))
    resources.add_terminology_table(project_id, "误传库", _entries(("错字", "Typo")))

    remaining = resources.remove_terminology_table(project_id, "误传库")

    assert [item["alias"] for item in remaining] == ["保留库"]
    assert [item["source"] for item in resources.multilingual_terminology(project_id)] == ["明月"]
    with pytest.raises(ProjectProfileError):
        resources.remove_terminology_table(project_id, "误传库")


def test_reuploading_the_same_alias_creates_an_independent_table(tmp_path):
    _, _, resources, project_id = _setup(tmp_path)

    resources.add_terminology_table(project_id, "库A", _entries(("旧", "Old")))
    resources.add_terminology_table(project_id, "库B", _entries(("乙", "B")))
    resources.add_terminology_table(project_id, "库A", _entries(("新", "New")))

    sources = {item["source"] for item in resources.multilingual_terminology(project_id)}
    assert sources == {"旧", "新", "乙"}
    assert {item["alias"] for item in resources.terminology_tables(project_id)} == {"库A", "库B", "库A (2)"}


def test_legacy_single_table_project_still_reads(tmp_path):
    """老项目 profile 里只有 terminology，没有 terminology_tables。"""

    projects_dir, _, _, project_id = _setup(tmp_path)
    legacy = projects_dir / project_id / "terminology.multilingual.json"
    legacy.write_text(
        json.dumps(
            {"schema_version": 2, "items": _entries(("明月", "Bright Moon"))},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    profile_path = projects_dir / project_id / "profile.json"
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    raw["terminology"] = legacy.name
    profile_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    reloaded = ProjectResourceManager(ProjectRegistry(projects_dir))
    assert [item["source"] for item in reloaded.multilingual_terminology(project_id)] == ["明月"]


def test_tables_survive_a_manager_restart(tmp_path):
    projects_dir, _, resources, project_id = _setup(tmp_path)
    resources.add_terminology_table(project_id, "持久库", _entries(("明月", "Bright Moon")))

    reloaded = ProjectResourceManager(ProjectRegistry(projects_dir))

    assert [item["alias"] for item in reloaded.terminology_tables(project_id)] == ["持久库"]
    assert [item["source"] for item in reloaded.multilingual_terminology(project_id)] == ["明月"]


def test_blank_alias_is_rejected(tmp_path):
    _, _, resources, project_id = _setup(tmp_path)

    with pytest.raises(ProjectProfileError):
        resources.add_terminology_table(project_id, "   ", _entries(("月", "Moon")))


def test_failed_profile_update_does_not_delete_or_orphan_terminology(tmp_path, monkeypatch):
    from app.services import project_service

    root, _, resources, pid = _setup(tmp_path)
    resources.add_terminology_table(pid, "Original", _entries(("月", "Moon")))
    folder = root / pid
    before = {p.name: p.read_bytes() for p in folder.glob("*.json")}
    write = project_service._atomic_write_text

    def write_except_profile(path, content):
        if path.name == "profile.json":
            raise OSError("disk full")
        write(path, content)

    monkeypatch.setattr(project_service, "_atomic_write_text", write_except_profile)
    with pytest.raises((OSError, ProjectProfileError)):
        resources.remove_terminology_table(pid, "Original")
    assert {p.name: p.read_bytes() for p in folder.glob("*.json")} == before
    with pytest.raises((OSError, ProjectProfileError)):
        resources.add_terminology_table(pid, "New", _entries(("月", "Luna")))
    assert {p.name: p.read_bytes() for p in folder.glob("*.json")} == before


@pytest.mark.parametrize("legacy", [False, True])
def test_detaching_an_external_glossary_never_deletes_shared_source(tmp_path, legacy):
    root, _, resources, pid = _setup(tmp_path)
    shared = root / "shared.json"
    shared.write_text(json.dumps(_entries(("月", "Moon"))))
    path = root / pid / "profile.json"
    raw = json.loads(path.read_text())
    if legacy:
        raw["terminology"] = "../shared.json"
    else:
        raw["terminology_tables"] = [{"alias": "shared", "path": str(shared)}]
    path.write_text(json.dumps(raw))
    assert resources.terminology(pid).lookup("月") == "Moon"
    alias = resources.terminology_tables(pid)[0]["alias"]
    assert resources.remove_terminology_table(pid, alias) == []
    assert shared.exists()
    assert not ProjectResourceManager(ProjectRegistry(root)).terminology(pid).lookup("月")


def test_future_legacy_upload_cannot_collide_with_a_user_table_alias(tmp_path):
    root, _, resources, pid = _setup(tmp_path)
    label = "原项目术语表（历史上传）"
    resources.add_terminology_table(pid, label, _entries(("月", "Luna")))
    resources.replace_terminology(pid, [{"source": "月", "target": "Moon"}])
    restarted = ProjectResourceManager(ProjectRegistry(root))
    assert {t["alias"] for t in restarted.terminology_tables(pid)} == {label, label + " (2)"}
    restarted.remove_terminology_table(pid, label)
    assert restarted.terminology(pid).lookup("月") == "Luna"


@pytest.mark.parametrize("malformed", [
    {"source": ["月"], "translations": {"en": "Moon"}},
    {"source": "月", "translations": {"en": {"word": "Moon"}}},
    {"source": "月", "translations": {"en": "Moon", "EN": "Luna"}},
    {"source": "月", "translations": {"en": "Moon"}, "category": ["bad"]},
])
def test_malformed_term_objects_and_duplicate_language_keys_do_not_replace_good_terms(tmp_path, malformed):
    _, _, resources, pid = _setup(tmp_path)
    resources.replace_terminology(pid, [{"source": "星", "target": "Star"}])
    with pytest.raises(ProjectProfileError):
        resources.replace_multilingual_terminology(pid, [malformed])
    assert resources.terminology(pid).lookup("星") == "Star"


def test_invalid_legacy_json_rows_are_not_silently_loaded_as_an_empty_table(tmp_path):
    root, _, resources, pid = _setup(tmp_path)
    resources.replace_terminology(pid, [{"source": "星", "target": "Star"}])
    path = resources.profile(pid).terminology_path
    path.write_text(json.dumps({"items": [None, "Moon"]}))
    with pytest.raises(ProjectProfileError):
        ProjectResourceManager(ProjectRegistry(root)).multilingual_terminology(pid)


def test_named_table_at_historical_storage_path_is_not_overwritten(tmp_path):
    root, _, resources, pid = _setup(tmp_path)
    path = root / pid / "profile.json"
    original = path.parent / "terminology.multilingual.json"
    original.write_text(json.dumps(_entries(("月", "Moon"))))
    raw = json.loads(path.read_text())
    raw["terminology_tables"] = [{"alias": "Base", "path": original.name}]
    path.write_text(json.dumps(raw))
    for translated in ["New", "Latest"]:
        resources.replace_terminology(pid, [{"source": "星", "target": translated}])
        assert resources.terminology(pid).lookup("月") == "Moon"
        assert resources.terminology(pid).lookup("星") == translated
        assert len(resources.multilingual_terminology(pid)) == 2
    assert json.loads(original.read_text()) == _entries(("月", "Moon"))


def test_unlink_failure_does_not_remove_the_registration(tmp_path, monkeypatch):
    from pathlib import Path

    root, _, resources, pid = _setup(tmp_path)
    resources.add_terminology_table(pid, "Base", _entries(("月", "Moon")))
    file = resources.profile(pid).terminology_tables[0][1]
    unlink = Path.unlink

    def preserve(path, **kwargs):
        if path == file:
            raise PermissionError("read-only")
        unlink(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", preserve)
    with pytest.raises(ProjectProfileError):
        resources.remove_terminology_table(pid, "Base")
    assert ProjectResourceManager(ProjectRegistry(root)).terminology(pid).lookup("月") == "Moon"


@pytest.mark.parametrize("raw", [
    '{"source":"月","translations":{"en":"Moon","en":"Luna"}}',
    '{"source":"月","target":"Moon","target":"Luna"}',
    r'{"source":"月","target":"Mo\u0000on"}',
    r'{"source":"月","target":"\ud800"}',
])
def test_ambiguous_legacy_json_never_silently_rewrites_candidates(tmp_path, raw):
    root, _, resources, project_id = _setup(tmp_path)
    resources.replace_terminology(project_id, [{"source": "星", "target": "Star"}])
    path = resources.profile(project_id).terminology_path
    path.write_text(raw)
    manager = ProjectResourceManager(ProjectRegistry(root))
    with pytest.raises(ProjectProfileError):
        manager.multilingual_terminology(project_id)
    assert path.read_text() == raw


@pytest.mark.parametrize("raw", [
    '[]', 'null', '{"allow_web_search":false,"allow_web_search":true}',
    '{"target_lang":"en","target_lang":"ja"}', '{"style_guide":["bad"]}',
])
def test_bad_profile_does_not_enable_web_or_get_overwritten(tmp_path, raw):
    root, registry, _, project_id = _setup(tmp_path)
    path = root / project_id / "profile.json"
    path.write_text(raw)
    with pytest.raises(ProjectProfileError):
        registry.refresh(project_id)
    with pytest.raises(ProjectProfileError):
        registry.update_rag_library_ids(project_id, ["new"])
    assert path.read_text() == raw


@pytest.mark.parametrize(("field", "value"), [
    ("source_lang", []), ("target_lang", None), ("notes", {"bad": True}), ("category", [1]),
    ("table", ["bad"]), ("target", "M\x00oon"), ("source", "\ud800"),
])
def test_bad_linked_terminology_cannot_break_a_live_project(tmp_path, field, value):
    from fastapi import HTTPException

    from app.api.term_workbench import LinkedInput, linked_terms

    root, _, resources, project_id = _setup(tmp_path)
    original = {"source": "月", "target": "Moon", "source_lang": "zh", "target_lang": "en"}
    resources.set_linked_terminology(project_id, [original])
    path = root / project_id / "linked_terminology.json"
    before = path.read_bytes()
    payload = LinkedInput(project_id=project_id, items=[{**original, field: value}])
    with pytest.raises(HTTPException) as error:
        linked_terms(payload, resources)
    assert error.value.status_code in (400, 422)
    assert path.read_bytes() == before
    assert ProjectResourceManager(ProjectRegistry(root)).terminology(project_id).lookup("月") == "Moon"


@pytest.mark.parametrize("operation", ["tag", "alias", "term", "style"])
def test_project_rejects_unsafe_text_before_it_corrupts_a_file(tmp_path, operation):
    from app.errors import StyleGuideError

    root, registry, service, project_id = _setup(tmp_path)
    path = root / project_id
    before = {p.name: p.read_bytes() for p in path.glob("*.json")}
    with pytest.raises((ProjectProfileError, StyleGuideError)):
        if operation == "tag":
            registry.update_tag_rules(project_id, ["a\x00b"])
        elif operation == "alias":
            service.add_terminology_table(project_id, "a\x00b", _entries(("月", "Moon")))
        elif operation == "term":
            service.replace_multilingual_terminology(project_id, _entries(("月", "M\x00oon")))
        else:
            service.replace_style_guide(project_id, "a\x00b")
    assert {p.name: p.read_bytes() for p in path.glob("*.json")} == before
    assert registry.refresh(project_id).target_lang == "en"


def test_table_aliases_use_canonical_unicode_identity_on_upload_and_reload(tmp_path):
    root, _, resources, pid = _setup(tmp_path)
    resources.add_terminology_table(pid, "Café", _entries(("月", "Moon")))
    resources.add_terminology_table(pid, "CAFE\u0301", _entries(("月", "Luna")))
    fresh = ProjectResourceManager(ProjectRegistry(root))
    assert [row["alias"] for row in fresh.terminology_tables(pid)] == ["Café", "CAFÉ (2)"]
    fresh.remove_terminology_table(pid, "Cafe\u0301")
    assert fresh.terminology(pid).lookup("月") == "Luna"


@pytest.mark.parametrize("invalid", [
    {}, ["bad"], [{"alias": "x"}], [{"alias": ["x"], "path": "x.json"}],
    [{"path": "x.json"}], [{"alias": " ", "path": "x.json"}],
])
def test_malformed_table_registrations_remain_recoverable_after_attempted_edits(tmp_path, invalid):
    root, _, resources, pid = _setup(tmp_path)
    config = root / pid / "profile.json"
    payload = json.loads(config.read_text())
    payload["terminology_tables"] = invalid
    before = json.dumps(payload)
    config.write_text(before)
    with pytest.raises(ProjectProfileError):
        resources.add_terminology_table(pid, "next", _entries(("月", "Moon")))
    assert config.read_text() == before


def _bind_external_resource(registry, path, *, key="terminology"):
    peer_id, peer = registry.create(name="Reader", source_lang="zh", target_lang="en", qdrant_collection="peer")
    config = peer.profile_dir / "profile.json"
    raw = json.loads(config.read_text())
    raw[key] = str(path)
    config.write_text(json.dumps(raw))
    return peer_id


@pytest.mark.parametrize("operation", ["replace", "remove-legacy", "remove-named", "replace-style"])
def test_editing_a_resource_in_its_own_directory_does_not_change_another_projects_copy(tmp_path, operation):
    root, registry, resources, pid = _setup(tmp_path)
    if operation == "replace-style":
        resources.replace_style_guide(pid, "Old voice")
        path = resources.profile(pid).style_guide_path
        peer = _bind_external_resource(registry, path, key="style_guide")
        assert resources.style_guide(peer).get_rules() == "Old voice"
        resources.replace_style_guide(pid, "New voice")
        assert resources.style_guide(pid).get_rules() == "New voice"
        assert resources.style_guide(peer).get_rules() == "Old voice"
        return

    if operation == "remove-named":
        resources.add_terminology_table(pid, "Base", _entries(("月", "Moon")))
        path = resources.profile(pid).terminology_tables[0][1]
    else:
        resources.replace_terminology(pid, [{"source": "月", "target": "Moon"}])
        path = resources.profile(pid).terminology_path
    peer = _bind_external_resource(registry, path)
    assert resources.terminology(peer).lookup("月") == "Moon"
    if operation == "replace":
        resources.replace_terminology(pid, [{"source": "月", "target": "Luna"}])
        assert resources.terminology(pid).lookup("月") == "Luna"
    else:
        alias = resources.terminology_tables(pid)[0]["alias"]
        assert resources.remove_terminology_table(pid, alias) == []
        assert resources.terminology(pid).lookup("月") is None
    assert ProjectResourceManager(ProjectRegistry(root)).terminology(peer).lookup("月") == "Moon"


@pytest.mark.asyncio
async def test_project_deletion_checks_shared_assets_before_erasing_local_or_vector_data(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from fastapi import HTTPException

    from app.api import projects

    root, registry, resources, pid = _setup(tmp_path)
    resources.add_terminology_table(pid, "Base", _entries(("月", "Moon")))
    path = resources.profile(pid).terminology_tables[0][1]
    config = root / pid / "profile.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "collection_managed": True}))
    peer = _bind_external_resource(registry, path)
    rag = AsyncMock()
    libraries = Mock()
    libraries.list.return_value = []
    from app.services.import_jobs import ImportJobStore

    jobs = ImportJobStore(tmp_path / "jobs")
    monkeypatch.setattr(projects, "get_import_job_store", lambda: jobs)
    monkeypatch.setattr(projects, "get_rag_library_registry", lambda: libraries)
    with pytest.raises(HTTPException) as error:
        await projects.delete_project(pid, resources, rag)
    assert error.value.status_code == 409
    rag.delete_collection.assert_not_awaited()
    with pytest.raises(ProjectProfileError):
        registry.delete(pid)
    assert config.exists() and path.exists() and resources.terminology(peer).lookup("月") == "Moon"
    assert registry.delete(peer)
    rag.delete_collection.return_value = True
    assert (await projects.delete_project(pid, resources, rag)).project_deleted
    assert not path.exists()
    rag.delete_collection.assert_awaited_once()


@pytest.mark.parametrize("kind", ["linked", "legacy", "named"])
def test_other_profile_resources_inside_the_project_are_not_overwritten_or_removed(tmp_path, kind):
    root, _, resources, pid = _setup(tmp_path)
    if kind == "linked":
        original = {"source": "月", "target": "Moon", "source_lang": "zh", "target_lang": "en"}
        resources.set_linked_terminology(pid, [original])
        path = root / pid / "linked_terminology.json"
    elif kind == "legacy":
        resources.replace_terminology(pid, [{"source": "月", "target": "Moon"}])
        path = resources.profile(pid).terminology_path
    else:
        resources.add_terminology_table(pid, "Base", _entries(("月", "Moon")))
        path = resources.profile(pid).terminology_tables[0][1]
    config = root / pid / "profile.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "prompt_notes": path.name}))
    before = resources.prompt_notes(pid)
    assert "Moon" in before
    if kind == "legacy":
        resources.replace_terminology(pid, [{"source": "月", "target": "Luna"}])
        assert resources.terminology(pid).lookup("月") == "Luna"
    elif kind == "linked":
        with pytest.raises(ProjectProfileError):
            resources.set_linked_terminology(pid, [])
    else:
        resources.remove_terminology_table(pid, "Base")
    assert resources.prompt_notes(pid) == before


def test_failed_style_registration_never_overwrites_or_leaves_unpublished_files(tmp_path, monkeypatch):
    from app.services import project_service

    root, _, resources, pid = _setup(tmp_path)
    folder = root / pid
    before = {p.name: p.read_bytes() for p in folder.iterdir() if not p.name.startswith(".")}

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(project_service, "_set_profile_asset", fail)
    with pytest.raises((ProjectProfileError, OSError)):
        resources.replace_style_guide(pid, "New voice")
    assert not resources.style_guide(pid).get_rules()
    assert {p.name: p.read_bytes() for p in folder.iterdir() if not p.name.startswith(".")} == before


@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("read", ["terminology", "multilingual_terminology", "terminology_tables"])
def test_registered_glossary_file_disappearing_is_not_an_empty_table(tmp_path, named, read):
    _, _, manager, pid = _setup(tmp_path)
    if named:
        manager.add_terminology_table(pid, "Base", _entries(("月", "Moon")))
        alias, path = manager.profile(pid).terminology_tables[0]
    else:
        manager.replace_terminology(pid, [{"source": "月", "target": "Moon"}])
        path = manager.profile(pid).terminology_path
        alias = manager.terminology_tables(pid)[0]["alias"]
    before = manager.terminology(pid)
    path.unlink()
    with pytest.raises(ProjectProfileError):
        getattr(manager, read)(pid)
    assert before.lookup("月") == "Moon"
    assert manager.remove_terminology_table(pid, alias) == []
    assert manager.terminology(pid).lookup("月") is None


def test_broken_sibling_must_not_leave_a_failed_delete_partially_applied(tmp_path):
    _, _, manager, pid = _setup(tmp_path)
    manager.add_terminology_table(pid, "First", _entries(("月", "Moon")))
    manager.add_terminology_table(pid, "Second", _entries(("日", "Sun")))
    (_, first), (_, second) = manager.profile(pid).terminology_tables
    second.write_text("{")
    profile = manager.profile(pid).profile_dir / "profile.json"
    before = profile.read_bytes(), first.read_bytes()
    with pytest.raises(ProjectProfileError):
        manager.remove_terminology_table(pid, "First")
    assert profile.read_bytes() == before[0]
    assert first.read_bytes() == before[1]
    assert manager.remove_terminology_table(pid, "Second")[0]["alias"] == "First"
