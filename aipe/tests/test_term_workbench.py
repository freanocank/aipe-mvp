import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import HTTPException
from openai import AsyncOpenAI

from app.api.term_workbench import (
    ExtractInput,
    TranslateTermsInput,
    extract_round,
    translate_terms,
)
from app.config import Settings
from app.dependencies import get_llm_service
from app.errors import TranslationError
from app.main import app
from app.services.llm_service import LLMService
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.rag_service import RAGService
from app.services.search_budget import bounded_search


class Model:
    def __init__(self, output):
        self.output = output

    async def translate(self, _messages, **_options):
        return json.dumps(self.output, ensure_ascii=False)


@pytest.mark.asyncio
async def test_extraction_retains_only_terms_grounded_in_the_source_cells():
    payload = ExtractInput(source_lang="zh", target_lang="de", rows=[
        {"row_id": "row-2", "source": "进入月影镇，领取猎人徽章", "target": "Jägerabzeichen"},
        {"row_id": "row-3", "source": "离开月影镇，装备 Skill+Chest"},
    ])
    result = await extract_round(payload, Model({"terms": [
        {"term": "月影镇", "row_id": "row-999"},
        {"term": "猎人徽章", "row_id": "row-3", "category": "道具"},
        {"term": "Skill+Chest", "row_id": "row-3", "category": []},
        {"term": "Skill+", "row_id": "row-3"},
        {"term": "skill+chest", "row_id": "row-3"},
        {"term": "hest", "row_id": []},
        {"term": "Jägerabzeichen", "row_id": "row-2"},
        {"term": "风暴城", "row_id": "row-2"},
    ]}))
    assert result == {"terms": [
        {"term": "猎人徽章", "row_id": "row-2", "category": "道具", "source_verified": False},
        {"term": "Skill+Chest", "row_id": "row-3", "category": "", "source_verified": True},
    ]}
    assert await extract_round(payload, Model({"terms": []})) == {"terms": []}


@pytest.mark.asyncio
async def test_extraction_matches_names_beside_han_text_and_prompts_with_source_only():
    rows = [{"row_id": "row-2", "key": "role-name", "source": "她和Salvatore在等The Brotherhood及Felixson。", "target": "Nur Zieltext"}]
    translate = AsyncMock(return_value=json.dumps({"terms": [
        {"term": term, "row_id": "row-2"}
        for term in ("Salvatore", "The Brotherhood", "Felix", "salvatore", "Zieltext")
    ]}))
    llm = SimpleNamespace(translate=translate)

    for round_index in range(3):
        payload = ExtractInput(source_lang="zh", target_lang="de", rows=rows, round_index=round_index)
        result = await extract_round(payload, llm)
        assert [item["term"] for item in result["terms"]] == ["Salvatore", "The Brotherhood"]

    prompts = [call.args[0] for call in translate.await_args_list]
    assert len({messages[0]["content"] for messages in prompts}) == 3
    for messages in prompts:
        assert json.loads(messages[1]["content"])["rows"] == [{"source_index": 0, "source": rows[0]["source"]}]


@pytest.mark.asyncio
async def test_indexed_terms_require_the_exact_quote_and_the_specified_source_row():
    rows = [
        {"row_id": "row-12", "source": "清浊二气"},
        {"row_id": "row-35", "source": "她见到Salvatore。"},
        {"row_id": "row-49", "source": "Skill Chest"},
    ]
    payload = ExtractInput(source_lang="zh", target_lang="en", rows=rows)
    model = Model({"terms": [
        {"term": "Salvatore", "source_index": "1", "source_quote": "Salvatore"},
        {"term": "Salvatore", "source_index": 0, "source_quote": "Salvatore"},
        {"term": "Salvatore", "source_index": 1, "source_quote": "他见到Salvatore。"},
        {"term": "Salvatore", "source_index": 1},
        {"term": "Salvatore", "source_index": 1, "source_quote": "Salvatore", "row_id": "row-12"},
        {"term": "Salvatore", "source_index": True, "source_quote": "Salvatore"},
        {"term": "Salvatore", "source_index": 1.1, "source_quote": "Salvatore"},
        {"term": "Salvatore", "source_index": -1, "source_quote": "Salvatore"},
        {"term": "清气", "source_index": 0, "source_quote": "清气"},
        {"term": "Salva", "source_index": 1, "source_quote": "Salva"},
        {"term": "SkillChest", "source_index": 2, "source_quote": "SkillChest"},
        {"term": "skill Chest", "source_index": 2, "source_quote": "skill Chest"},
    ]})
    assert await extract_round(payload, model) == {"terms": [
        {"term": "Salvatore", "row_id": "row-35", "category": "", "source_verified": True},
    ]}


@pytest.mark.asyncio
@pytest.mark.parametrize("first_reply", ["valid", "reject-options", "truncated"])
async def test_extract_route_uses_the_configured_flash_and_profile(first_reply, monkeypatch):
    settings = Settings(_env_file=None, llm_api_key="test", llm_model="deepseek-flash",
                        llm_base_url="https://test.invalid/v1")
    service = LLMService(settings)
    requests = []

    def provider(request):
        body = json.loads(request.content)
        requests.append(body)
        if first_reply == "reject-options" and len(requests) == 1:
            return httpx.Response(400, json={"error": {"message": "unsupported response_format"}})
        assert "中文游戏" in body["messages"][0]["content"]
        if "translations" in body["messages"][0]["content"]:
            assert "项目译名规则" in body["messages"][0]["content"]
            content = {"translations": [{"term": "霜吹港", "translation": "Frostwind Harbor"}]}
        else:
            assert json.loads(body["messages"][1]["content"])["rows"] == [
                {"source_index": 0, "source": "进入霜吹港。"},
            ]
            content = {"terms": [{"term": "霜吹港", "category": "地点与区域", "source_index": 0,
                                  "source_quote": "霜吹港"}]}
        finish = "length" if first_reply == "truncated" and len(requests) == 1 else "stop"
        return httpx.Response(200, json={
            "choices": [{"finish_reason": finish, "message": {"content": json.dumps(content)}}],
        })

    await service._chat_client.close()
    async with AsyncOpenAI(
        api_key="test", base_url=settings.llm_base_url, max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(provider)),
    ) as service._chat_client:
        monkeypatch.setitem(app.dependency_overrides, get_llm_service, lambda: service)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            payload = {"source_lang": "zh", "target_lang": "en", "profile": "game_zh"}
            response = await client.post("/api/v1/terminology/extract-round", json={
                **payload, "rows": [{"row_id": "row-21", "source": "进入霜吹港。",
                                     "key": "private-id", "target": "private-target"}],
            })
            assert response.status_code == 200, response.text
            assert response.json()["terms"] == [
                {"term": "霜吹港", "category": "地点与区域", "row_id": "row-21", "source_verified": True},
            ]
            response = await client.post("/api/v1/terminology/translate-candidates", json={
                **payload, "terms": [{"source": "霜吹港"}],
            })
            assert response.status_code == 200, response.text
            assert response.json()["translations"] == {"霜吹港": "Frostwind Harbor"}
    await service._embed_client.close()
    assert len(requests) == (2 if first_reply == "valid" else 3)
    assert all(request["model"] == "deepseek-flash" for request in requests)
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert requests[0]["thinking"] == {"type": "disabled"}
    if first_reply == "reject-options":
        assert "response_format" not in requests[1] and "thinking" not in requests[1]


@pytest.mark.asyncio
async def test_extraction_retries_unusable_model_replies_with_a_limit():
    payload = ExtractInput(source_lang="zh", target_lang="de", rows=[{"row_id": "row-2", "source": "进入月影镇"}])
    translate = AsyncMock(side_effect=[
        "invalid JSON",
        '{"terms": [{"term": "风暴城", "row_id": "row-2"}]}',
        '{"terms": [{"term": "月影镇", "row_id": "row-2"}]}',
    ])
    llm = SimpleNamespace(translate=translate)
    assert (await extract_round(payload, llm))["terms"][0]["term"] == "月影镇"
    assert translate.await_count == 3
    translate.reset_mock(side_effect=True)
    translate.return_value = '{"terms": [{"term": "风暴城", "row_id": "row-2"}]}'
    with pytest.raises(HTTPException) as exc:
        await extract_round(payload, llm)
    assert exc.value.status_code == 502
    assert exc.value.detail["code"] == "term_extraction_invalid_response"
    assert translate.await_count == 3


@pytest.mark.asyncio
async def test_term_translation_requires_complete_known_sources():
    payload = TranslateTermsInput(source_lang="zh", target_lang="en", terms=[{"source": "月影镇"}])
    with pytest.raises(HTTPException):
        await translate_terms(payload, Model({"translations": [{"term": "别的词", "translation": "Wrong"}]}))
    assert await translate_terms(payload, Model({"translations": [{"term": "月影镇", "translation": "Moonshade"}]})) == {"translations": {"月影镇": "Moonshade"}}


@pytest.mark.asyncio
async def test_translation_includes_confirmed_references_without_adding_them_to_output():
    captured = []

    class ReferenceModel(Model):
        async def translate(self, messages, **options):
            captured.extend(messages)
            return await super().translate(messages, **options)

    payload = TranslateTermsInput(source_lang="en", target_lang="de",
        terms=[{"source": "Lucky Crystal Chest", "context": "Open the Lucky Crystal Chest.",
                "target_context": "Öffne die Glückskristalltruhe."}],
        references=[{"source": "Lucky Crystal", "target": "Glückskristall"}])
    model = ReferenceModel({"translations": [{"term": "Lucky Crystal Chest", "translation": "Glückskristalltruhe"}]})
    assert await translate_terms(payload, model) == {"translations": {"Lucky Crystal Chest": "Glückskristalltruhe"}}
    assert json.loads(captured[1]["content"])["references"] == payload.references
    assert json.loads(captured[1]["content"])["terms"] == payload.terms
    assert "逐字复制该片段" in captured[0]["content"]
    payload.references = [{"source": "Lucky Crystal", "target": ""}]
    with pytest.raises(HTTPException, match="参考术语"):
        await translate_terms(payload, model)


def test_linked_confirmed_terms_preserve_legacy_tables_and_filter_languages(tmp_path):
    registry = ProjectRegistry(tmp_path / "projects")
    project_id, _ = registry.create(name="terms", source_lang="zh", target_lang="en", qdrant_collection="terms")
    resources = ProjectResourceManager(registry)
    resources.add_terminology_table(project_id, "旧术语表", [{"source": "主城", "translations": {"en": "Capital"}}])
    assert resources.terminology(project_id).find_matches("月影镇") == []
    resources.set_linked_terminology(project_id, [
        {"source": "月影镇", "target": "Moonshade", "source_lang": "zh", "target_lang": "en"},
        {"source": "月影镇", "target": "Moonshade Town", "source_lang": "zh", "target_lang": "en"},
        {"source": "错误语种", "target": "Ville", "source_lang": "zh", "target_lang": "fr"},
        {"source": "Other source", "target": "Wrong", "source_lang": "de", "target_lang": "en"},
    ])
    merged = resources.multilingual_terminology(project_id)
    assert {item["source"] for item in merged} == {"主城", "月影镇"}
    assert {item["translations"]["en"] for item in merged if item["source"] == "月影镇"} == {"Moonshade", "Moonshade Town"}
    assert resources.terminology(project_id).find_matches("月影镇")
    resources.set_linked_terminology(project_id, [])
    assert {item["source"] for item in resources.multilingual_terminology(project_id)} == {"主城"}
    assert resources.terminology(project_id).find_matches("月影镇") == []


@pytest.mark.asyncio
async def test_search_deadline_cancels_work_and_skips_repeated_waits():
    class Search:
        settings = SimpleNamespace(rag_search_timeout=0.02)
        calls = 0
        cancelled = False

        @bounded_search
        async def read(self):
            self.calls += 1
            try:
                await asyncio.sleep(10)
            finally:
                self.cancelled = True

    search = Search()
    with pytest.raises(TranslationError, match="超时"):
        await search.read()
    assert search.cancelled and search.calls == 1
    with pytest.raises(TranslationError, match="暂时不可用"):
        await search.read()
    assert search.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [True, False])
async def test_search_does_not_probe_or_create_empty_or_missing_collections(empty):
    from qdrant_client.http.exceptions import UnexpectedResponse
    settings = SimpleNamespace(qdrant_collection="empty", rag_threshold=.5, rag_top_k=3,
                               rag_dense_prefetch=20, rag_sparse_prefetch=20,
                               rag_ingest_batch_size=64, rag_ingest_concurrency=6)
    llm = SimpleNamespace(embed=AsyncMock())
    service = RAGService(settings, llm)
    get_collection = AsyncMock(return_value=SimpleNamespace(points_count=0))
    if not empty:
        get_collection.side_effect = UnexpectedResponse(status_code=404, reason_phrase="Not Found", content=b"", headers={})
    client = SimpleNamespace(get_collection=get_collection, create_collection=AsyncMock())
    service._client_instance, service._client_loop = client, asyncio.get_running_loop()
    assert await service.search("测试原文") == []
    assert (await service.search_with_diagnostics("测试原文"))[0] == []
    llm.embed.assert_not_called()
    client.create_collection.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("partial", [False, True])
async def test_chat_first_output_and_idle_deadlines_close_provider_stream(partial):
    class Stream:
        closed = False
        sent = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if partial and not self.sent:
                self.sent = True
                return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="开始"))])
            await asyncio.sleep(10)

        async def close(self):
            self.closed = True

    stream = Stream()

    async def create(**_kwargs):
        return stream

    service = LLMService(Settings(_env_file=None, llm_api_key="test", chat_first_token_timeout=0.02, chat_idle_timeout=0.02, chat_total_timeout=0.1))
    service._chat_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chunks = []
    with pytest.raises(TranslationError, match="中断" if partial else "超时"):
        async for chunk in service.stream_chat([{"role": "user", "content": "你好"}]):
            assert isinstance(chunk, str)
            chunks.append(chunk)
    assert chunks == (["开始"] if partial else [])
    assert stream.closed


@pytest.mark.asyncio
async def test_nominal_profile_filters_grounded_actions_before_returning_votes():
    rows = [
        {"row_id": "r1", "source": "暴击时检查暴击率、暴击伤害，准备反击，施加冻结和沉痛反击。"},
        {"row_id": "r2", "source": "准备", "resource_group": "SkillCard18"},
        {"row_id": "r3", "source": "准备", "resource_group": "Monster8"},
    ]
    def item(term, category, index=0):
        return {"term": term, "source_quote": term, "source_index": index, "category": category}

    replies = [item(term, "伤害与属性") for term in ("暴击", "暴击率", "暴击伤害")]
    replies += [item("反击", "战斗与探索机制"), item("沉痛反击", "卡牌与技能"),
                item("冻结", "状态与特质"), *(item("准备", "卡牌与技能", i) for i in range(3))]
    llm = SimpleNamespace(translate=AsyncMock(return_value=json.dumps({"terms": replies})))
    payload = ExtractInput(source_lang="zh", target_lang="en", rows=rows, profile="game_zh")
    for round_index in range(3):
        payload.round_index = round_index
        result = await extract_round(payload, llm)
        assert [(i["term"], i["row_id"]) for i in result["terms"]] == [
            ("暴击率", "r1"), ("暴击伤害", "r1"), ("沉痛反击", "r1"), ("冻结", "r1"), ("准备", "r2"),
        ]
        messages = llm.translate.await_args.args[0]
        assert "名词、名词短语和形容词" in messages[0]["content"]
        assert "SkillCard18" not in messages[1]["content"]
    llm.translate.return_value = json.dumps({"terms": replies[:1]})
    assert await extract_round(payload, llm) == {"terms": []}
    assert llm.translate.await_count == 4
    payload.profile = None
    assert (await extract_round(payload, llm))["terms"][0]["term"] == "暴击"
