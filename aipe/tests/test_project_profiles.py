from __future__ import annotations

import json

import pytest

from app.services.project_context_service import ProjectContextError
from app.services.project_service import (
    ProjectProfileError,
    ProjectRegistry,
    ProjectResourceManager,
)


def _write_project(
    root,
    name: str,
    *,
    language_pair: str = "ZH-EN",
    source_lang: str = "zh",
    target_lang: str = "en",
    term_source: str,
    term_target: str,
    style: str,
    collection: str,
) -> None:
    project_dir = root / name
    project_dir.mkdir(parents=True)
    (project_dir / "terms.json").write_text(
        json.dumps(
            [{"source": term_source, "target": term_target}], ensure_ascii=False
        ),
        encoding="utf-8",
    )
    (project_dir / "style.md").write_text(style, encoding="utf-8")
    (project_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": name,
                "language_pair": language_pair,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "game": name,
                "background": f"{name} background",
                "style_guide": "style.md",
                "terminology": "terms.json",
                "qdrant_collection": collection,
                "web_search_prefix": name,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_registry_resolves_default_and_relative_assets(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "wwm/zh-en",
        term_source="燕云",
        term_target="Where Winds Meet",
        style="WWM style",
        collection="wwm_corpus",
    )

    registry = ProjectRegistry(projects_dir=projects, default_project="wwm/zh-en")
    profile = registry.get(None)

    assert profile.name == "wwm/zh-en"
    assert profile.source_lang == "zh"
    assert profile.target_lang == "en"
    assert profile.qdrant_collection == "wwm_corpus"
    assert profile.reference_qdrant_collection is None
    assert profile.web_search_prefix == "wwm/zh-en"
    assert profile.style_guide_path.name == "style.md"
    assert profile.terminology_path.name == "terms.json"
    assert profile.style_guide_path.read_text(encoding="utf-8") == "WWM style"


def test_registry_loads_separate_monolingual_reference_collection(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "lom/zh-en",
        term_source="克莱恩",
        term_target="Klein",
        style="LOM style",
        collection="lom_zh_en_corpus",
    )
    profile_path = projects / "lom/zh-en/profile.json"
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    raw["reference_qdrant_collection"] = "lom_reference_en_sparse_v1"
    raw["reference_context"] = {"scene_chapter_map": {"scene.lom.chapter34": [34]}}
    profile_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    profile = ProjectRegistry(projects_dir=projects, default_project="lom/zh-en").get()

    assert profile.qdrant_collection == "lom_zh_en_corpus"
    assert profile.reference_qdrant_collection == "lom_reference_en_sparse_v1"
    assert profile.reference_context["scene_chapter_map"]["scene.lom.chapter34"] == [34]


def test_project_resources_keep_terminology_and_style_isolated(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "wwm/zh-en",
        term_source="燕云",
        term_target="Where Winds Meet",
        style="WWM style",
        collection="wwm_corpus",
    )
    _write_project(
        projects,
        "nrc/zh-en",
        term_source="洛克",
        term_target="Roco",
        style="NRC style",
        collection="nrc_zh_en_corpus",
    )
    manager = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="wwm/zh-en")
    )

    wwm_terms = manager.terminology("wwm/zh-en")
    nrc_terms = manager.terminology("nrc/zh-en")
    wwm_style = manager.style_guide("wwm/zh-en")
    nrc_style = manager.style_guide("nrc/zh-en")

    assert [m.target for m in wwm_terms.find_matches("燕云江湖")] == [
        "Where Winds Meet"
    ]
    assert nrc_terms.find_matches("燕云江湖") == []
    assert [m.target for m in nrc_terms.find_matches("洛克王国")] == ["Roco"]
    assert wwm_style.get_rules() == "WWM style"
    assert nrc_style.get_rules() == "NRC style"


def test_project_resource_replacements_persist_to_profile_assets(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "wwm/zh-en",
        term_source="燕云",
        term_target="Where Winds Meet",
        style="WWM style",
        collection="wwm_corpus",
    )
    manager = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="wwm/zh-en")
    )

    manager.replace_terminology(
        "wwm/zh-en",
        [{"source": "问剑", "target": "Ask the Sword", "category": "skill"}],
    )
    manager.replace_style_guide("wwm/zh-en", "Persisted style", filename="uploaded.md")

    restarted = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="wwm/zh-en")
    )
    terms = restarted.terminology("wwm/zh-en")
    style = restarted.style_guide("wwm/zh-en")

    assert [m.target for m in terms.find_matches("问剑")] == ["Ask the Sword"]
    assert style.get_rules() == "Persisted style"


def test_registry_rejects_unknown_project(tmp_path):
    registry = ProjectRegistry(
        projects_dir=tmp_path / "projects", default_project="wwm/zh-en"
    )
    with pytest.raises(ProjectProfileError):
        registry.get("missing/en")


def test_registry_maps_legacy_target_only_ids_to_language_pair_profiles(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "isekai/en-de",
        language_pair="EN-DE",
        source_lang="en",
        target_lang="de",
        term_source="Village Elder",
        term_target="Dorfältester",
        style="DE style",
        collection="isekai_de_corpus",
    )
    registry = ProjectRegistry(projects_dir=projects, default_project="isekai/de")

    profile = registry.get(None)
    alias_profile = registry.get("isekai/de")

    assert profile is alias_profile
    assert profile.name == "isekai/en-de"
    assert profile.source_lang == "en"
    assert profile.target_lang == "de"


def _write_context_project(root, *, mode: str = "enforce") -> None:
    project_dir = root / "demo" / "zh-en"
    canonical_dir = project_dir / "sources" / "canonical"
    canonical_dir.mkdir(parents=True)
    (canonical_dir / "entities.json").write_text(
        json.dumps(
            {
                "schema": "aipe.entities",
                "version": 1,
                "entities": [
                    {
                        "id": "entity.alice",
                        "entity_type": "character",
                        "names": {"source": ["甲", "甲的化名"], "target": ["Alice"]},
                        "facts": [
                            {
                                "text": "甲说话冷静。",
                                "verification_status": "source_backed",
                                "provenance": {
                                    "source_id": "source.demo",
                                    "coordinate": "L1",
                                },
                            }
                        ],
                    },
                    {
                        "id": "entity.bob",
                        "entity_type": "character",
                        "names": {"source": ["乙"], "target": ["Bob"]},
                        "facts": [
                            {
                                "text": "乙是甲的联络人。",
                                "verification_status": "source_backed",
                                "provenance": {
                                    "source_id": "source.demo",
                                    "coordinate": "L2",
                                },
                            }
                        ],
                    },
                    {
                        "id": "entity.carol",
                        "entity_type": "character",
                        "names": {"source": ["丙"], "target": ["Carol"]},
                        "facts": [
                            {
                                "text": "不相关的秘密事实。",
                                "verification_status": "source_backed",
                                "provenance": {
                                    "source_id": "source.demo",
                                    "coordinate": "L3",
                                },
                            }
                        ],
                    },
                ],
                "relations": [
                    {
                        "id": "relation.alice.bob",
                        "from": "entity.alice",
                        "to": "entity.bob",
                        "relation_type": "trusted_contact_of",
                        "attributes": {"relationship_stage": "early"},
                        "verification_status": "source_backed",
                        "provenance": {"source_id": "source.demo", "coordinate": "L4"},
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (canonical_dir / "scenes.json").write_text(
        json.dumps(
            {
                "schema": "aipe.scenes",
                "version": 1,
                "scenes": [
                    {
                        "id": "scene.demo.handoff",
                        "title": "Secret handoff",
                        "participants": ["entity.alice", "entity.bob"],
                        "relationship_stage": "early",
                        "scene_tone": "tense",
                        "triggers": ["密令"],
                        "facts": ["甲向乙交付密令。"],
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (canonical_dir / "context_rules.json").write_text(
        json.dumps(
            {
                "schema": "aipe.context-rules",
                "version": 1,
                "rules": [
                    {
                        "id": "rule.alice.voice",
                        "target_lang": "en",
                        "rule_status": "draft",
                        "priority": 90,
                        "when": {"speaker_entity_ids": ["entity.alice"]},
                        "expect": {"voice": "calm Alice voice"},
                        "provenance": {"source_id": "source.demo", "coordinate": "L1"},
                    },
                    {
                        "id": "rule.alice.alias.voice",
                        "target_lang": "en",
                        "rule_status": "draft",
                        "priority": 95,
                        "when": {
                            "speaker_entity_ids": ["entity.alice"],
                            "contains_any": ["甲的化名"],
                        },
                        "expect": {"voice": "regal alias voice"},
                        "provenance": {"source_id": "source.demo", "coordinate": "L1"},
                    },
                    {
                        "id": "rule.bob.voice",
                        "target_lang": "en",
                        "rule_status": "draft",
                        "priority": 89,
                        "when": {"speaker_entity_ids": ["entity.bob"]},
                        "expect": {"voice": "rough Bob voice"},
                        "provenance": {"source_id": "source.demo", "coordinate": "L2"},
                    },
                    {
                        "id": "rule.stage.early",
                        "target_lang": "en",
                        "rule_status": "confirmed",
                        "priority": 80,
                        "when": {
                            "relationship_stages": ["early"],
                            "scene_tones": ["tense"],
                        },
                        "expect": {"register": "guarded"},
                        "provenance": {"source_id": "source.demo", "coordinate": "L4"},
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assets = {
        "entities": {
            "kind": "entity_registry",
            "path": "sources/canonical/entities.json",
            "required": True,
            "availability": "included",
        },
        "scenes": {
            "kind": "scene_registry",
            "path": "sources/canonical/scenes.json",
            "required": True,
            "availability": "included",
        },
        "rules": {
            "kind": "context_rules",
            "path": "sources/canonical/context_rules.json",
            "required": True,
            "availability": "included",
        },
        "missing_terms": {
            "kind": "terminology",
            "path": "raw/client-terms.xlsx",
            "required": True,
            "availability": "missing",
        },
    }
    capabilities = {
        "assets.entity_registry@1": {"required": True, "asset": "entities"},
        "assets.scene_registry@1": {"required": True, "asset": "scenes"},
        "language_policy.context_rules@1": {"required": True, "asset": "rules"},
        "terminology.client_locked@1": {"required": False, "asset": "missing_terms"},
    }
    (project_dir / "profile.json").write_text(
        json.dumps(
            {
                "profile_contract_version": 2,
                "name": "demo/zh-en",
                "language_pair": "ZH-EN",
                "source_lang": "zh",
                "target_lang": "en",
                "game": "Demo",
                "profile_status": "ready_with_gaps",
                "authority_policy": ["client", "profile_maintainer"],
                "terminology_status": {"state": "missing_client_asset"},
                "assets": assets,
                "context_pipeline": {"mode": mode},
                "capabilities": capabilities,
                "module_context_views": {
                    "translation": {
                        "capabilities": [
                            "assets.entity_registry@1",
                            "assets.scene_registry@1",
                            "language_policy.context_rules@1",
                        ],
                        "limits": {
                            "max_entities": 2,
                            "max_facts_per_entity": 1,
                            "max_relations": 1,
                            "max_rules": 3,
                            "max_chars": 3000,
                        },
                    }
                },
                "content_scope": {"units": 2},
                "workflow": {"review": "human"},
                "gaps": [{"id": "gap.terms", "status": "missing"}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def test_v2_profile_selects_only_relevant_context_and_honors_speaker_rules(tmp_path):
    projects = tmp_path / "projects"
    _write_context_project(projects)
    manager = ProjectResourceManager(ProjectRegistry(projects_dir=projects))

    profile = manager.profile("demo/zh-en")
    rendered = manager.project_context("demo/zh-en").render(
        ["把密令交给乙。"],
        content_type="话术",
        speakers=["甲"],
        addressees=["乙"],
        dialog_id="scene.demo.handoff",
    )

    assert profile.profile_contract_version == 2
    assert profile.profile_status == "ready_with_gaps"
    assert profile.context_pipeline_mode == "enforce"
    assert profile.authority_policy == ("client", "profile_maintainer")
    assert profile.terminology_status == {"state": "missing_client_asset"}
    assert profile.assets["missing_terms"].availability == "missing"
    assert profile.content_scope == {"units": 2}
    assert "Alice / 甲" in rendered and "Bob / 乙" in rendered
    assert "trusted_contact_of" in rendered
    assert "Secret handoff" in rendered
    assert "calm Alice voice" in rendered
    assert "rough Bob voice" not in rendered
    assert "register=guarded" in rendered
    assert "不相关的秘密事实" not in rendered


def test_v2_shadow_mode_validates_assets_without_injecting_context(tmp_path):
    projects = tmp_path / "projects"
    _write_context_project(projects, mode="shadow")
    manager = ProjectResourceManager(ProjectRegistry(projects_dir=projects))

    assert (
        manager.project_context("demo/zh-en").render(["甲拿到密令。"], speakers=["甲"])
        == ""
    )


def test_v2_context_rule_contains_any_matches_speaker_metadata_only(tmp_path):
    projects = tmp_path / "projects"
    _write_context_project(projects)
    manager = ProjectResourceManager(ProjectRegistry(projects_dir=projects))

    with_alias = manager.project_context("demo/zh-en").render(
        ["继续。"],
        speakers=["甲的化名"],
    )
    without_alias = manager.project_context("demo/zh-en").render(
        ["继续。"],
        speakers=["甲"],
    )

    assert "regal alias voice" in with_alias
    assert "regal alias voice" not in without_alias


def test_v2_profile_rejects_missing_included_asset(tmp_path):
    projects = tmp_path / "projects"
    _write_context_project(projects)
    profile_path = projects / "demo" / "zh-en" / "profile.json"
    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    payload["assets"]["entities"]["path"] = "sources/canonical/not-there.json"
    profile_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ProjectProfileError, match="asset 不存在"):
        ProjectRegistry(projects_dir=projects).get("demo/zh-en")


def test_v2_context_rules_reject_unknown_when_condition(tmp_path):
    projects = tmp_path / "projects"
    _write_context_project(projects)
    rules_path = projects / "demo" / "zh-en" / "sources" / "canonical" / "context_rules.json"
    payload = json.loads(rules_path.read_text(encoding="utf-8"))
    payload["rules"][0]["when"]["persona_ids"] = ["persona.alice"]
    rules_path.write_text(json.dumps(payload), encoding="utf-8")
    manager = ProjectResourceManager(ProjectRegistry(projects_dir=projects))

    with pytest.raises(ProjectContextError, match="未知 when 条件.*persona_ids"):
        manager.project_context("demo/zh-en").render(["甲继续说。"], speakers=["甲"])


def _context_fixture(tmp_path, **limits):
    _write_context_project(tmp_path)
    path = tmp_path / "demo/zh-en/profile.json"
    profile = json.loads(path.read_text())
    profile["target_langs"] = ["en", "ja"]
    profile["module_context_views"]["translation"]["limits"].update(limits)
    profile["module_context_views"]["empty"] = {"capabilities": []}
    path.write_text(json.dumps(profile))
    return ProjectResourceManager(ProjectRegistry(tmp_path))


def test_context_module_does_not_inherit_other_modules_assets(tmp_path):
    svc = _context_fixture(tmp_path).project_context("demo/zh-en")
    assert "calm Alice voice" in svc.render(["甲"], speakers=["甲"])
    empty = svc.render(["甲"], speakers=["甲"], module="empty")
    assert "calm Alice voice" not in empty and "Alice / 甲" not in empty


@pytest.mark.parametrize("maximum", [0, 10, 120])
def test_context_never_exceeds_requested_budget(tmp_path, maximum):
    svc = _context_fixture(tmp_path, max_chars=maximum).project_context("demo/zh-en")
    assert len(svc.render(["甲"], speakers=["甲"])) <= maximum


def test_context_respects_zero_rules(tmp_path):
    svc = _context_fixture(tmp_path, max_rules=0).project_context("demo/zh-en")
    assert "calm Alice voice" not in svc.render(["甲"], speakers=["甲"])


def test_explicit_context_keeps_row_associations(tmp_path):
    svc = _context_fixture(tmp_path).project_context("demo/zh-en")
    text = svc.render(
        ["甲", "乙", "丙"], speakers=["甲", "乙", "甲"],
        addressees=["Teacher", "Student", "Teacher"],
        context_notes=["greet", "reply", "farewell"],
    )
    assert any("Teacher" in line and "farewell" in line and "3" in line for line in text.splitlines())
    assert not any("Teacher" in line and "Student" in line for line in text.splitlines())


@pytest.mark.asyncio
async def test_dialog_rules_follow_selected_target_language(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.services.style_guide_service import ContentType, StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline

    manager = _context_fixture(tmp_path)
    path = tmp_path / "demo/zh-en/sources/canonical/context_rules.json"
    rules = json.loads(path.read_text())
    rules["rules"].append({
        **rules["rules"][0], "id": "ja.voice", "target_lang": "ja", "expect": {"voice": "JA_STYLE"}
    })
    path.write_text(json.dumps(rules))
    llm = SimpleNamespace(translate=AsyncMock(return_value="1. OK\n2. OK"))
    pipe = TranslationPipeline(
        TerminologyService(), SimpleNamespace(), StyleGuideService(), llm, project_resources=manager
    )
    for target in ["en", "ja", "en"]:
        await pipe.translate_dialog(
            ["你好", "再见"], ["甲", "甲"], content_type=ContentType.SPEECH, project_id="demo/zh-en",
            enable_rag=False, source_lang="zh", target_lang=target,
        )
        prompt = llm.translate.await_args.args[0][-1]["content"]
        assert ("calm Alice voice" in prompt) == (target == "en")
        assert ("JA_STYLE" in prompt) == (target == "ja")


def test_another_worker_sees_edited_context_rules(tmp_path):
    manager = _context_fixture(tmp_path)
    pinned = manager.project_context("demo/zh-en")
    before = pinned.translation_digest
    path = tmp_path / "demo/zh-en/sources/canonical/context_rules.json"
    path.write_text(path.read_text().replace("calm Alice voice", "updated voice"))
    updated = manager.project_context("demo/zh-en")
    assert updated.translation_digest != before
    assert "updated voice" in updated.render(["甲"], speakers=["甲"])
    assert "calm Alice voice" in pinned.render(["甲"], speakers=["甲"])


@pytest.mark.asyncio
async def test_single_speaker_respects_zero_context_budget(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.services.style_guide_service import StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline

    llm = SimpleNamespace(translate=AsyncMock(return_value="Hello"))
    pipe = TranslationPipeline(
        TerminologyService(), SimpleNamespace(), StyleGuideService(), llm,
        project_resources=_context_fixture(tmp_path, max_chars=0),
    )
    await pipe.translate_single(
        "你好", project_id="demo/zh-en", speaker="HIDDEN_SPEAKER", enable_rag=False,
    )
    assert "HIDDEN_SPEAKER" not in str(llm.translate.await_args)


@pytest.mark.parametrize("filename", ["profile.json", "style.md", "terms.json"])
def test_same_size_and_timestamp_cannot_hide_new_project_content(tmp_path, filename):
    import os

    _write_project(tmp_path, "game", term_source="月", term_target="Moon", style="Moon", collection="Moon")
    manager = ProjectResourceManager(ProjectRegistry(tmp_path, default_project="game"))
    profile = manager.profile()
    guide = manager.style_guide()
    terms = manager.terminology()

    path = tmp_path / "game" / filename
    original = path.stat()
    path.write_bytes(path.read_bytes().replace(b"Moon", b"Luna"))
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    current = path.stat()
    assert (current.st_ino, current.st_size, current.st_mtime_ns) == (
        original.st_ino, original.st_size, original.st_mtime_ns,
    )
    if filename == "profile.json":
        assert manager.profile().qdrant_collection == "Luna"
    elif filename == "style.md":
        assert manager.style_guide().get_rules() == "Luna"
    else:
        assert manager.terminology().lookup("月") == "Luna"
    assert profile.qdrant_collection == guide.get_rules() == terms.lookup("月") == "Moon"


def test_same_size_context_rule_edit_refreshes_future_jobs(tmp_path):
    import os

    manager = _context_fixture(tmp_path)
    pinned = manager.project_context("demo/zh-en")
    before = pinned.translation_digest
    path = tmp_path / "demo/zh-en/sources/canonical/context_rules.json"
    original = path.stat()
    path.write_text(path.read_text().replace("calm Alice voice", "loud Alice voice"))
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    updated = manager.project_context("demo/zh-en")
    assert updated.translation_digest != before
    assert "loud Alice voice" in updated.render(["甲"], speakers=["甲"])
    assert "calm Alice voice" in pinned.render(["甲"], speakers=["甲"])


def _edit_context(tmp_path, key, edit):
    path = tmp_path / f"demo/zh-en/sources/canonical/{key}.json"
    doc = json.loads(path.read_text())
    edit(doc)
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize("asset", ["entities", "scenes", "context_rules"])
def test_context_asset_with_duplicate_fields_cannot_silently_change_a_prompt(tmp_path, asset):
    manager = _context_fixture(tmp_path)
    path = tmp_path / f"demo/zh-en/sources/canonical/{asset}.json"
    path.write_text('{"version": 42,' + path.read_text()[1:])
    with pytest.raises(ProjectContextError):
        manager.project_context("demo/zh-en").render(["甲"])


@pytest.mark.parametrize(("asset", "apply"), [
    ("entities", lambda d: d["entities"][0].update(facts=["not a record"])),
    ("entities", lambda d: d["entities"][0].update(names={"source": "甲乙"})),
    ("entities", lambda d: d["relations"][0].update(to=[])),
    ("scenes", lambda d: d["scenes"][0].update(triggers="密令")),
    ("scenes", lambda d: d["scenes"][0].update(participants=[{}])),
    ("scenes", lambda d: d["scenes"].append(dict(d["scenes"][0]))),
    ("context_rules", lambda d: d["rules"][0].update(priority="high")),
    ("context_rules", lambda d: d["rules"][0].update(when={"contains_any": "密令"})),
    ("context_rules", lambda d: d["rules"][0].update(when={"speaker_entity_ids": [None]})),
    ("context_rules", lambda d: d["rules"].append(dict(d["rules"][0]))),
])
def test_invalid_context_is_rejected_before_rendering_any_rows(tmp_path, asset, apply):
    manager = _context_fixture(tmp_path)
    _edit_context(tmp_path, asset, apply)
    svc = manager.project_context("demo/zh-en")
    with pytest.raises(ProjectContextError):
        _ = svc.translation_digest


def test_context_does_not_inject_rejected_or_deprecated_evidence(tmp_path):
    manager = _context_fixture(tmp_path)

    def reject(document):
        document["entities"][0]["facts"][0]["verification_status"] = "rejected"
        document["relations"][0]["verification_status"] = "deprecated"

    _edit_context(tmp_path, "entities", reject)
    _edit_context(tmp_path, "scenes", lambda d: d["scenes"][0].update(facts=[
        {"text": "old scene", "verification_status": "Rejected"}, "kept scene",
    ]))
    _edit_context(tmp_path, "context_rules", lambda d: d["rules"][0].update(rule_status=" Rejected "))
    prompt = manager.project_context("demo/zh-en").render(["甲把密令给乙"], speakers=["甲"])
    assert "kept scene" in prompt and "乙是甲的联络人" in prompt
    for rejected in ("甲说话冷静", "trusted_contact_of", "old scene", "calm Alice voice"):
        assert rejected not in prompt


def test_context_rule_conjunctions_must_be_satisfied_on_one_row(tmp_path):
    manager = _context_fixture(tmp_path)
    scene = manager.project_context("demo/zh-en")
    text = scene.render(["继续", "甲的化名"], speakers=["甲", "乙"],
                        relationship_stages=["early", "late"], scene_tones=["calm", "tense"])
    assert "regal alias voice" not in text
    assert "register=guarded" not in text
    assert "calm Alice voice" in text and "rough Bob voice" in text
    matched = scene.render(["甲的化名", "继续"], speakers=["甲", "乙"],
                           relationship_stages=["early", "late"], scene_tones=["tense", "calm"])
    assert "regal alias voice" in matched and "register=guarded" in matched


def test_explicit_scene_and_stage_outrank_dialog_ids_and_inferred_triggers(tmp_path):
    manager = _context_fixture(tmp_path)
    _edit_context(tmp_path, "scenes", lambda d: d["scenes"].append({
        "id": "scene.other", "aliases": ["other"], "title": "Public square",
    }))
    scene = manager.project_context("demo/zh-en")
    explicit = scene.render(["密令"], dialog_id="scene.demo.handoff", scene_ids=["other"])
    assert "Public square" in explicit and "Secret handoff" not in explicit
    unknown = scene.render(["密令"], scene_ids=["unregistered"])
    assert "Secret handoff" not in unknown
    late = scene.render(["密令"], relationship_stages=["late"], scene_tones=["calm"])
    assert "Secret handoff" in late and "register=guarded" not in late
    assert "关系阶段=early" not in late and "语气=tense" not in late


def test_multi_scene_dialog_keeps_each_scene_and_scopes_rules_to_matching_lines(tmp_path):
    manager = _context_fixture(tmp_path)
    _edit_context(tmp_path, "scenes", lambda d: d["scenes"].append({
        "id": "scene.other", "aliases": ["other"], "title": "Public square",
    }))
    _edit_context(tmp_path, "context_rules", lambda d: d["rules"].append({
        "id": "only.here", "when": {"scene_ids": ["scene.other"]}, "expect": "public voice",
    }))
    text = manager.project_context("demo/zh-en").render(
        ["走", "走"], scene_ids=["other", "scene.demo.handoff"],
    )
    assert "Public square" in text and "Secret handoff" in text
    assert any("public voice" in line and "第 1 行" in line for line in text.splitlines())
    assert any("guarded" in line and "第 2 行" in line for line in text.splitlines())


@pytest.mark.parametrize("speaker", ["甲乙", "entity.bob"])
def test_exact_speaker_name_or_id_wins_over_short_aliases(tmp_path, speaker):
    manager = _context_fixture(tmp_path)
    _edit_context(tmp_path, "entities", lambda d: d["entities"][1]["names"]["source"].append("甲乙"))
    text = manager.project_context("demo/zh-en").render(["甲"], speakers=[speaker])
    assert "rough Bob voice" in text
    assert "calm Alice voice" not in text


@pytest.mark.parametrize("bad", [False, [[]], ["unknown"]])
def test_invalid_module_references_raise_project_errors(tmp_path, bad):
    manager = _context_fixture(tmp_path)
    path = tmp_path / "demo/zh-en/profile.json"
    data = json.loads(path.read_text())
    data["module_context_views"]["translation"]["capabilities"] = bad
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectProfileError):
        manager.profile("demo/zh-en")


def test_alias_reference_and_entity_limits_are_applied_per_context_row(tmp_path):
    manager = _context_fixture(tmp_path)
    _edit_context(tmp_path, "context_rules", lambda d: d["rules"].append({
        "id": "both", "when": {"speaker_entity_ids": ["entity.alice"], "entity_ids": ["entity.carol"]},
        "expect": "only with Carol", "priority": 100,
    }))
    scene = manager.project_context("demo/zh-en")
    assert "only with Carol" not in scene.render(["你好", "丙"], speakers=["甲", None])
    assert "only with Carol" in scene.render(["丙", "你好"], speakers=["甲", None])
