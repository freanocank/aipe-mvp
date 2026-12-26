"""Check the intersections between project-aware MVP and workbench features."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app import migrate_rag_language_payload as migration
from app.api.projects import delete_project
from app.api.translate import _translation_languages
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.style_guide_service import ContentType
from app.utils.progress_tracker import ProgressTracker
from scripts import import_sdltm_incremental as sdltm
from tests.pipeline_fakes import make_pipeline
from tests.test_project_profiles import _write_context_project


@pytest.mark.asyncio
async def test_legacy_scene_and_protected_tokens_reach_one_prompt(tmp_path):
    _write_context_project(tmp_path)
    resources = ProjectResourceManager(ProjectRegistry(tmp_path))
    pipe, _, _, llm = make_pipeline()
    pipe.project_resources = resources
    await pipe.translate_single(
        "把密令交给乙。{count}",
        project_id="demo/zh-en",
        content_type=ContentType.SPEECH,
        speaker="甲",
        addressee="乙",
        dialog_id="scene.demo.handoff",
        protected_tokens=["{count}"],
        enable_rag=False,
    )
    prompt = llm.calls[0][-1]["content"]
    assert "trusted_contact_of" in prompt and "calm Alice voice" in prompt
    assert "## 强制 Tag 保护约束" in prompt and "`{count}`" in prompt
    with pytest.raises(HTTPException) as exc:
        await delete_project("demo/zh-en", resources, AsyncMock())
    assert exc.value.status_code == 409
    assert (tmp_path / "demo/zh-en/profile.json").is_file()


def test_bilingual_csv_is_scoped_to_primary_language(tmp_path):
    project = tmp_path / "demo"
    project.mkdir()
    (project / "profile.json").write_text(
        json.dumps(
            {
                "name": "demo",
                "source_lang": "en",
                "target_langs": ["de", "fr"],
                "terminology": "terms.csv",
            }
        )
    )
    (project / "terms.csv").write_text("source,target\nMoon,Mond\n")
    resources = ProjectResourceManager(ProjectRegistry(tmp_path))
    assert _translation_languages(
        project_id="demo", source_lang=None, target_lang=None, resources=resources
    ) == ("en", "de")
    assert resources.terminology("demo").lookup("Moon") == "Mond"
    assert resources.terminology("demo", target_lang="fr").lookup("Moon") is None


@pytest.mark.asyncio
async def test_legacy_resume_default_tokens_only(tmp_path):
    tracker = ProgressTracker("legacy", tmp_path)
    args = {"total": 1, "batch_size": 1, "total_batches": 1, "sources": ["a"]}
    await tracker.init(**args, context={"enable_rag": True})
    await tracker.init(**args, context={"enable_rag": True, "protected_tokens": [[]]})
    with pytest.raises(ValueError, match="protected_tokens"):
        await tracker.init(
            **args, context={"enable_rag": True, "protected_tokens": [["a"]]}
        )


@pytest.mark.asyncio
async def test_sdltm_scan_and_upsert_use_the_same_language_pair():
    client = AsyncMock()
    client.scroll.return_value = ([], None)
    await sdltm.scan_existing_pairs(client, "test", 10, "en", "de")
    conditions = client.scroll.await_args.kwargs["scroll_filter"].must
    candidate = sdltm.Candidate("Test", "Test", "Done", "test.sdltm", "en", "de")
    payload = sdltm._point_payload(candidate)
    assert (
        {c.key: c.match.value for c in conditions}
        == {key: payload[key] for key in ("source_lang", "target_lang")}
        == {"source_lang": "en", "target_lang": "de"}
    )
    assert sdltm.point_id_for(candidate) != sdltm.point_id_for(
        sdltm.replace(candidate, target_lang="fr")
    )


@pytest.mark.asyncio
async def test_migration_dry_run_skips_shared_and_multilingual(tmp_path, monkeypatch):
    registry = ProjectRegistry(tmp_path)
    for name, targets in [
        ("single", ["de"]),
        ("multi", ["de", "fr"]),
        ("shared", ["de"]),
    ]:
        registry.create(
            name=name,
            source_lang="en",
            target_lang="de",
            target_langs=targets,
            qdrant_collection=name,
        )
    client = AsyncMock()
    client.scroll.return_value = ([SimpleNamespace(id=1, payload={})], None)
    monkeypatch.setattr(migration, "AsyncQdrantClient", lambda **kwargs: client)
    monkeypatch.setattr(migration, "get_project_registry", lambda: registry)
    library = SimpleNamespace(collection="shared", owner_project_id=None, id="library")
    monkeypatch.setattr(
        migration,
        "get_rag_library_registry",
        lambda: SimpleNamespace(list=lambda: [library]),
    )
    assert await migration.migrate(apply=False) == 1
    assert client.scroll.await_count == 1
    assert client.scroll.await_args.kwargs["collection_name"] == "single"
    client.set_payload.assert_not_called()


def test_release_version_matches_package():
    import tomllib
    from pathlib import Path

    from app import __version__
    from app.schemas.capabilities import HealthResponse

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    assert (
        HealthResponse().engine_version == __version__ == project["project"]["version"]
    )


@pytest.mark.parametrize("marker,managed", [(None, True), (False, False)])
def test_old_workbench_projects_keep_ownership(tmp_path, marker, managed):
    registry = ProjectRegistry(tmp_path)
    project_id, profile = registry.create(
        name="Demo", source_lang="zh", target_lang="en", qdrant_collection="demo"
    )
    path = profile.profile_dir / "profile.json"
    data = json.loads(path.read_text())
    data.pop("api_managed")
    if marker is not None:
        data["api_managed"] = marker
    path.write_text(json.dumps(data))
    assert registry.refresh(project_id).api_managed is managed


def test_external_profiles_are_opt_in_and_directory_scoped(tmp_path, monkeypatch):
    from pydantic import ValidationError

    from app.api.term_workbench import ExtractInput
    from app.config import get_settings
    from app.services.term_profiles import load_profile

    args = {"source_lang": "zh", "target_lang": "en", "rows": [{"row_id": "1", "source": "A"}]}
    monkeypatch.setattr(get_settings(), "term_profiles_dir", None)
    (tmp_path / "example.yaml").write_text("game_type: Example")
    with pytest.raises(ValidationError):
        ExtractInput(**args, profile="example")
    monkeypatch.setattr(get_settings(), "term_profiles_dir", str(tmp_path))
    assert (
        load_profile(ExtractInput(**args, profile="example").profile)["game_type"]
        == "Example"
    )
    for invalid in ["../example", "missing", "/example", "example.yaml"]:
        with pytest.raises(ValidationError):
            ExtractInput(**args, profile=invalid)


def test_runtime_requirements_match_both_install_paths():
    import tomllib
    from pathlib import Path

    root = Path(__file__).parents[1]
    runtime = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    requirements = {
        line.strip() for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert set(runtime["dependencies"]) == requirements


def test_chinese_tokenizers_can_start_from_a_cold_python_cache(tmp_path):
    import subprocess
    import sys

    check = r"""
import jieba
from jieba import posseg
assert jieba.lcut("月光无垠，支付50元。AI-2.0\r\n速率3.14%") == [
    "月光", "无垠", "，", "支付", "50", "元", "。", "AI", "-", "2.0", "\r\n", "速率", "3.14%"
]
assert [(t.word, t.flag) for t in posseg.cut("支付", HMM=False)] == [("支付", "v")]
"""
    subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-X", f"pycache_prefix={tmp_path}", "-c", check],
        check=True, timeout=30,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "acknowledged", "cycled", "empty", "dry"])
async def test_language_migration_marks_only_writes_and_never_trusts_partial_updates(tmp_path, monkeypatch, outcome):
    from app.config import Settings
    from app.errors import TranslationError
    from app.utils.progress_tracker import CorpusRevisions

    settings = Settings(_env_file=None, progress_dir=str(tmp_path / "progress"))
    registry = ProjectRegistry(tmp_path / "projects")
    registry.create(name="solo", source_lang="en", target_lang="de", qdrant_collection="solo")
    client = AsyncMock()
    client.collection_exists.return_value = True
    point = SimpleNamespace(id=1, payload={} if outcome != "empty" else {"source_lang": "en", "target_lang": "de"})
    client.scroll.side_effect = [([point], n) for n in ([1, 2, 1, None] if outcome == "cycled" else [None])]
    client.set_payload.return_value = SimpleNamespace(status=outcome)
    monkeypatch.setattr(migration, "get_settings", lambda: settings)
    monkeypatch.setattr(migration, "AsyncQdrantClient", lambda **kwargs: client)
    monkeypatch.setattr(migration, "get_project_registry", lambda: registry)
    monkeypatch.setattr(migration, "get_rag_library_registry", lambda: SimpleNamespace(list=list))
    versions = CorpusRevisions(settings.progress_dir)
    if outcome in {"acknowledged", "cycled"}:
        with pytest.raises(TranslationError):
            await migration.migrate(apply=outcome != "cycled")
    else:
        assert await migration.migrate(apply=outcome != "dry") == int(outcome != "empty")
    assert bool(versions.snapshot(("solo",))) == (outcome in {"completed", "acknowledged"})
    client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_migration_does_not_leak_a_client_when_registry_fails(monkeypatch):
    factory = AsyncMock()
    opened = []
    monkeypatch.setattr(migration, "AsyncQdrantClient", lambda **kw: opened.append(factory) or factory)

    def broken():
        raise ValueError("bad registry")

    monkeypatch.setattr(migration, "get_rag_library_registry", broken)
    with pytest.raises(ValueError, match="bad registry"):
        await migration.migrate(apply=False)
    assert not opened or factory.close.await_count == 1
