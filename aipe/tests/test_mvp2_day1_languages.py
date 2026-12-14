from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.api.rag import search as rag_search_endpoint
from app.schemas.rag import RAGSearchRequest
from app.schemas.translate import TranslationResult
from app.services.batch_processor import BatchProcessor
from app.services.languages import LanguageContractError
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.translation_pipeline import TranslationPipeline
from app.utils.progress_tracker import _state_mismatches


def test_multilingual_project_profile_persists_primary_and_all_targets(tmp_path):
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    project_id, profile = registry.create(
        name="MVP2",
        source_lang="zh",
        target_lang="ja",
        target_langs=["ja", "ko"],
        qdrant_collection="mvp2_multilingual",
    )

    assert profile.target_lang == "ja"
    assert profile.target_langs == ("ja", "ko")
    assert registry.get(project_id).target_langs == ("ja", "ko")
    raw = (root / project_id / "profile.json").read_text(encoding="utf-8")
    assert '"target_langs": [' in raw


def test_legacy_project_without_language_fields_keeps_zh_en_defaults(tmp_path):
    root = tmp_path / "projects"
    profile_dir = root / "legacy"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.json").write_text(
        json.dumps({"name": "Legacy", "qdrant_collection": "legacy_collection"}),
        encoding="utf-8",
    )

    profile = ProjectRegistry(root).get("legacy")

    assert profile.source_lang == "zh"
    assert profile.target_lang == "en"
    assert profile.target_langs == ("en",)
    assert profile.language_pair == "ZH-EN"


def test_project_profile_can_derive_primary_from_target_langs(tmp_path):
    root = tmp_path / "projects"
    profile_dir = root / "multilingual"
    profile_dir.mkdir(parents=True)
    (profile_dir / "profile.json").write_text(
        json.dumps(
            {
                "name": "Multilingual",
                "source_lang": "zh",
                "target_langs": ["ja", "ko"],
                "qdrant_collection": "multilingual_collection",
            }
        ),
        encoding="utf-8",
    )

    profile = ProjectRegistry(root).get("multilingual")

    assert profile.target_lang == "ja"
    assert profile.target_langs == ("ja", "ko")
    assert profile.language_pair == "ZH-JA"


def test_pipeline_resolves_requested_target_from_project_allowlist(tmp_path):
    root = tmp_path / "projects"
    registry = ProjectRegistry(root)
    project_id, _ = registry.create(
        name="MVP2",
        source_lang="zh",
        target_lang="ja",
        target_langs=["ja", "ko"],
        qdrant_collection="mvp2_pipeline",
    )
    pipeline = object.__new__(TranslationPipeline)
    pipeline.project_resources = ProjectResourceManager(registry)

    context = pipeline._resolve_project(
        project_id,
        None,
        source_lang="zh",
        target_lang="ko",
    )

    assert context.source_lang == "zh"
    assert context.target_lang == "ko"
    assert "ZH-KO" in context.base_system
    with pytest.raises(LanguageContractError) as exc_info:
        pipeline._resolve_project(
            project_id,
            None,
            source_lang="zh",
            target_lang="de",
        )
    assert exc_info.value.code == "language_target_not_configured"
    with pytest.raises(LanguageContractError) as incomplete:
        pipeline._resolve_project(
            project_id,
            None,
            source_lang=None,
            target_lang="ko",
        )
    assert incomplete.value.code == "language_pair_incomplete"


@pytest.mark.asyncio
async def test_batch_processor_forwards_language_pair_to_pipeline(tmp_path):
    calls = []

    class Pipeline:
        async def translate_single(self, source, **kwargs):
            calls.append(kwargs)
            return TranslationResult(source=source, translation="確認", status="success")

    settings = SimpleNamespace(
        batch_size=10,
        max_concurrent=1,
        batch_sleep=0,
        progress_dir=tmp_path / "progress",
        default_project=None,
        cluster_enabled=False,
        cluster_pair_threshold=0.9,
        cluster_min_coverage=0.5,
        cluster_max_group_size=10,
    )
    processor = BatchProcessor(Pipeline(), settings)

    await processor.process(
        ["确认"],
        "mvp2-day1-language-pass-through",
        source_lang="zh",
        target_lang="ja",
        enable_rag=False,
    )

    assert calls[0]["source_lang"] == "zh"
    assert calls[0]["target_lang"] == "ja"


@pytest.mark.parametrize("scope", ["global", "special"])
@pytest.mark.asyncio
async def test_non_project_rag_requires_complete_language_pair(monkeypatch, scope):
    class Registry:
        def resolve(self, requested_scope, library_id=None):
            return SimpleNamespace(
                id=library_id or requested_scope,
                name=requested_scope,
                collection=f"{requested_scope}_collection",
            )

    class RAG:
        async def search(self, *_args, **_kwargs):
            raise AssertionError("incomplete language pair must fail before RAG search")

    monkeypatch.setattr("app.api.rag.get_rag_library_registry", lambda: Registry())
    request = RAGSearchRequest(
        query="确认",
        scope=scope,
        library_id="special-kb" if scope == "special" else None,
        source_lang="zh",
    )

    with pytest.raises(HTTPException) as exc_info:
        await rag_search_endpoint(
            request,
            svc=RAG(),
            settings=SimpleNamespace(),
            projects=SimpleNamespace(),
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail["code"] == "language_pair_incomplete"


def test_legacy_progress_defaults_to_zh_en_but_rejects_other_target():
    state = {
        "total": 1,
        "batch_size": 1,
        "total_batches": 1,
        "sources": ["确认"],
        "content_types": [None],
        "units": [[0]],
        "orig_to_unique": [0],
        "context": {"enable_rag": True},
    }
    requested = {
        **state,
        "context": {
            "enable_rag": True,
            "source_lang": "zh",
            "target_lang": "en",
        },
    }

    assert _state_mismatches(state, requested) == []
    requested["context"]["target_lang"] = "ja"
    assert _state_mismatches(state, requested) == ["context.target_lang"]
