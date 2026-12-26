from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import UploadFile

from app.api.projects import get_project_language_prompt
from app.api.terminology import upload_multilingual_terminology
from app.config import Settings
from app.schemas.rag import CorpusEntry
from app.services.language_prompts import (
    LANGUAGE_PROMPT_TEMPLATES,
    language_prompt_section,
    normalize_language_preferences,
)
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.rag_service import RAGService
from app.services.style_guide_service import ContentType, StyleGuideService
from app.services.translation_prompts import (
    base_system_for_project,
    build_single_messages,
)
from app.utils.file_parser import parse_multilingual_terminology_bytes


@pytest.mark.parametrize("target_lang", sorted(LANGUAGE_PROMPT_TEMPLATES))
def test_every_mvp_target_has_language_rules(target_lang):
    preferences = normalize_language_preferences(None, [target_lang])
    prompt = language_prompt_section(target_lang, preferences)

    assert f"## {target_lang.upper()} target-language rules" in prompt
    assert "register: neutral" in prompt


def test_language_preferences_validate_language_specific_options():
    normalized = normalize_language_preferences(
        {
            "ja": {"register": "formal", "politeness": "desu_masu"},
            "de": {"address_form": "du"},
        },
        ["ja", "de"],
    )

    assert normalized["ja"] == {
        "register": "formal",
        "politeness": "desu_masu",
    }
    assert normalized["de"]["address_form"] == "du"
    with pytest.raises(ValueError):
        normalize_language_preferences({"ja": {"address_form": "du"}}, ["ja"])


def test_prompt_sections_follow_the_multilingual_precedence():
    profile = SimpleNamespace(
        game="Game",
        language_pair="ZH-EN",
        source_lang="zh",
        target_lang="en",
        background=None,
        language_preferences={"en": {"register": "formal", "locale": "en-GB"}},
    )
    style = StyleGuideService()
    style.load("Use the approved project voice.", filename="voice.md")
    messages = build_single_messages(
        "开始",
        [],
        [],
        ContentType.UI,
        style_guide_svc=style,
        base_system=base_system_for_project(profile),
        target_lang="en",
    )
    system = messages[0]["content"]
    user = messages[1]["content"]

    assert system.index("富文本与变量标记规则") < system.index("Project language preferences")
    assert system.index("Project language preferences") < system.index("## 风格指南")
    assert system.index("## 风格指南") < system.index("EN target-language rules")
    assert "AIPE 反馈优化规则" in user


def test_wide_glossary_parser_preserves_missing_languages_and_variants():
    parsed = parse_multilingual_terminology_bytes(
        "source,en,ja,category,notes\n开始,Start,開始,UI,button\n退出,Exit,,,\n待定,,,,\n".encode(),
        "glossary.csv",
        ["en", "ja", "ko"],
    )

    assert parsed == [
        {
            "source": "开始",
            "translations": {"en": "Start", "ja": "開始"},
            "category": "UI",
            "notes": "button",
        },
        {"source": "退出", "translations": {"en": "Exit"}},
        {"source": "待定", "translations": {}},
    ]
    variants = parse_multilingual_terminology_bytes(
        b"source,en\nStart,Begin\nstart,Commence\n", "duplicate.csv", ["en"],
    )
    assert [item["translations"]["en"] for item in variants] == ["Begin", "Commence"]


@pytest.mark.asyncio
async def test_multilingual_upload_preserves_contextual_variants(tmp_path: Path):
    registry = ProjectRegistry(tmp_path / "projects")
    project_id, _ = registry.create(
        name="Duplicate glossary",
        source_lang="zh",
        target_lang="en",
        qdrant_collection="duplicate_glossary",
    )
    upload = UploadFile(
        filename="duplicate.csv",
        file=BytesIO(b"source,en\nHello,Hello\nhello,Hi\n"),
    )

    resources = ProjectResourceManager(registry)
    await upload_multilingual_terminology(
        project_id=project_id, file=upload, project_resources=resources, settings=Settings(),
    )
    assert [item["translations"]["en"] for item in resources.multilingual_terminology(project_id)] == ["Hello", "Hi"]


def test_multilingual_terminology_projects_by_target_and_pair_upload_preserves_others(
    tmp_path: Path,
):
    registry = ProjectRegistry(tmp_path / "projects")
    project_id, _ = registry.create(
        name="Wide glossary",
        source_lang="zh",
        target_lang="en",
        target_langs=["en", "ja"],
        qdrant_collection="wide_glossary",
    )
    resources = ProjectResourceManager(registry)
    resources.replace_multilingual_terminology(
        project_id,
        [
            {
                "source": "开始",
                "translations": {"en": "Start", "ja": "開始"},
            }
        ],
    )

    assert resources.terminology(project_id, target_lang="en").lookup("开始") == "Start"
    assert resources.terminology(project_id, target_lang="ja").lookup("开始") == "開始"

    resources.replace_terminology(
        project_id,
        [{"source": "开始", "target": "Begin"}],
        target_lang="en",
    )
    assert resources.terminology(project_id, target_lang="en").lookup("开始") == "Begin"
    assert resources.terminology(project_id, target_lang="ja").lookup("开始") == "開始"


@pytest.mark.asyncio
async def test_chat_language_prompt_endpoint_uses_project_target_preferences(tmp_path: Path):
    registry = ProjectRegistry(tmp_path / "projects")
    project_id, _ = registry.create(
        name="Chat prompt",
        source_lang="zh",
        target_lang="ja",
        target_langs=["ja"],
        language_preferences={"ja": {"politeness": "desu_masu"}},
        qdrant_collection="chat_prompt",
    )

    response = await get_project_language_prompt(
        project_id,
        "ja",
        ProjectResourceManager(registry),
    )

    assert response.target_lang == "ja"
    assert "JA target-language rules" in response.prompt
    assert "politeness: desu_masu" in response.prompt

@pytest.mark.asyncio
async def test_rag_index_and_search_include_language_payload_and_filter():
    settings = SimpleNamespace(
        qdrant_collection="test",
        rag_threshold=0.5,
        rag_top_k=3,
        rag_dense_prefetch=20,
        rag_sparse_prefetch=20,
        rag_ingest_batch_size=64,
        rag_ingest_concurrency=6,
    )
    llm = SimpleNamespace(
        embed=AsyncMock(return_value=[1.0, 0.0]),
        embed_batch=AsyncMock(return_value=[[1.0, 0.0]]),
    )
    service = RAGService(settings, llm)
    service._ensure_collection = AsyncMock()
    service._read_collection_size = AsyncMock(return_value=2)
    client = SimpleNamespace(
        upsert=AsyncMock(return_value=SimpleNamespace(status="completed")),
        query_points=AsyncMock(return_value=SimpleNamespace(points=[])),
    )
    service._client_instance = client
    service._client_loop = asyncio.get_running_loop()

    await service.index(
        [CorpusEntry(source="开始", target="開始")],
        source_lang="zh",
        target_lang="ja",
    )
    point = client.upsert.await_args.kwargs["points"][0]
    assert point.payload["source_lang"] == "zh"
    assert point.payload["target_lang"] == "ja"

    await service.search("开始", source_lang="zh", target_lang="ja")
    language_filter = client.query_points.await_args.kwargs["query_filter"]
    conditions = {condition.key: condition.match.value for condition in language_filter.must}
    assert conditions == {"source_lang": "zh", "target_lang": "ja"}
