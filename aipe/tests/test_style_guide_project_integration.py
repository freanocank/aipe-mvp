import json

from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.style_guide_service import ContentType


def test_project_style_guide_persists_and_is_injected_into_prompt(tmp_path):
    projects_dir = tmp_path / "projects"
    registry = ProjectRegistry(projects_dir)
    project_id, _ = registry.create(
        name="Style Guide Project",
        source_lang="zh",
        target_lang="en",
        qdrant_collection="style_guide_project",
    )
    resources = ProjectResourceManager(registry)
    rules = "UI strings must be concise.\nUse sentence case."

    service = resources.replace_style_guide(project_id, rules, filename="voice.md")

    assert service.get_rules() == rules
    assert rules in service.build_system_prompt_for_type("BASE", ContentType.UNKNOWN)
    profile = json.loads(
        (projects_dir / project_id / "profile.json").read_text(encoding="utf-8")
    )
    assert profile["style_guide"] == "style_guide.md"
    assert (projects_dir / project_id / "style_guide.md").read_text(encoding="utf-8") == rules

    reloaded = ProjectResourceManager(ProjectRegistry(projects_dir)).style_guide(project_id)
    assert reloaded.get_rules() == rules
    assert rules in reloaded.build_system_prompt_for_type("BASE", ContentType.UNKNOWN)


def test_multilingual_legacy_guides_and_translation_context(tmp_path):
    from app.services.style_guide_service import StyleGuideService
    from app.services.terminology_service import TerminologyService
    from app.services.translation_pipeline import TranslationPipeline

    registry = ProjectRegistry(tmp_path)
    project, profile = registry.create(
        name="Game", source_lang="en", target_lang="de", target_langs=["de", "fr"],
        qdrant_collection="guide_test",
    )
    path = profile.profile_dir / "profile.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "style_guide": "style_guide.md"}))
    legacy = profile.profile_dir / "style_guide.md"
    legacy.write_text("FR注意点\nFR\nFrench only")
    resources = ProjectResourceManager(ProjectRegistry(tmp_path))
    pipeline = TranslationPipeline(TerminologyService(), None, StyleGuideService(), None, project_resources=resources)

    def rules(target):
        return pipeline._resolve_project(project, None, source_lang="en", target_lang=target).style_guide_svc.get_rules()

    assert not rules("de")
    assert rules("fr") == legacy.read_text()
    resources.replace_style_guide(project, "German only", target_lang="de")
    assert rules("de") == "German only"
    assert rules("fr") == legacy.read_text()
    legacy.write_text("Shared project voice")
    reloaded = ProjectResourceManager(ProjectRegistry(tmp_path))
    assert reloaded.style_guide(project, target_lang="fr").legacy_shared
    assert reloaded.style_guide(project, target_lang="de").get_rules() == "German only"
