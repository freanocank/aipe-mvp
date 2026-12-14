from types import SimpleNamespace

import pytest

from app.schemas.rag import RAGSearchResult
from app.services.knowledge_relevance import (
    mentioned_languages,
    select_localization_references,
)


def reference(title, similarity=0.7, **metadata):
    return RAGSearchResult(source=title, target=title, score=1.0, similarity=similarity,
                           metadata={"title": title, "source_lang": "zh", "target_lang": "en", **metadata})


def select(items, question="检查法语阴阳性", target="en"):
    return select_localization_references(items, question=question, target_lang=target, top_k=3)


def test_question_subject_overrides_upload_and_document_language_pair():
    french = reference("法语（fr）")
    assert select([reference("德语（de）"), french, reference("俄语（ru）")]) == [french]


def test_comparison_keeps_both_requested_languages():
    french, japanese = reference("法语（fr）"), reference("日语（ja）")
    assert select([french, japanese, reference("德语（de）")], "比较法语和日语的标点") == [french, japanese]


def test_generic_relevant_guidance_is_kept_without_filling_with_weak_candidates():
    tags = reference("Tag、变量与格式", 0.8)
    weak = reference("通用建议", 0.2)
    assert select([tags, weak], "法语中的变量如何保护？") == [tags]
    assert select([weak]) == []


def test_document_target_is_used_only_if_question_names_no_language():
    english = reference("English UI")
    assert select([reference("法语（fr）"), english], "检查当前译文", "en") == [english]


def test_upload_language_pair_and_body_mentions_are_not_topic_labels():
    general = reference("通用规则", target_lang="ja")
    general.source = "法语规则不能直接套用到英语；请按项目要求保护变量。"
    assert select([general]) == [general]


def test_missing_cosine_is_not_replaced_by_the_rrf_score():
    legacy = reference("法语（fr）", None)
    assert select([legacy]) == [legacy]
    assert legacy.similarity is None


def test_codes_and_language_names_do_not_match_partial_words():
    assert mentioned_languages("French / 日本語 / fr-CA") == {"fr", "ja"}
    assert mentioned_languages("framerate, rendering and identifier") == set()
    assert mentioned_languages("Que signifie le mot de ?") == set()


@pytest.mark.asyncio
async def test_search_overfetches_before_filtering_and_keeps_project_query(monkeypatch):
    from app.api.knowledge_base import search_knowledge_bases
    from app.schemas.knowledge_base import KnowledgeSearchRequest

    french = reference("法语（fr）")
    captured = {}

    class RAG:
        async def search(self, query, *, collection, **kwargs):
            captured[collection] = {"query": query, **kwargs}
            if collection == "project":
                return [reference("原文件译例")]
            return [reference("German"), reference("Japanese"), reference("Russian"), french]

    monkeypatch.setattr("app.api.knowledge_base.get_knowledge_base_registry", lambda: SimpleNamespace(
        get=lambda _: SimpleNamespace(collection="l10n", chunks=20),
    ))
    projects = SimpleNamespace(profile=lambda _: SimpleNamespace(source_lang="zh", target_lang="en", target_langs=("en",), qdrant_collection="project"))
    response = await search_knowledge_bases(KnowledgeSearchRequest(
        query="鬼魅化身", question="请检查法语用法", source_lang="zh", target_lang="en",
        project_id="project/demo", kb_scopes=["project_rag", "l10n_kb"],
    ), svc=RAG(), projects=projects)
    assert captured["project"]["query"] == "鬼魅化身"
    assert captured["l10n"]["query"] == "请检查法语用法\n鬼魅化身"
    assert captured["l10n"]["top_k"] > 3
    assert response.results_by_scope["l10n_kb"] == [french]
