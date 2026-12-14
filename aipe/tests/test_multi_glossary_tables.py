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

    projects_dir, registry, resources, project_id = _setup(tmp_path)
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
