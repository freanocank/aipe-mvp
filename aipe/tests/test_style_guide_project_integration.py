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
