"""TranslationPipeline 单元测试。

LLM / Embedding 全部用 fake 实现，不依赖任何外部服务。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.schemas.rag import RAGSearchResult
from app.schemas.terminology import TermEntry
from app.schemas.web_search import WebSearchResult
from app.services.project_service import (
    ProjectProfile,
    ProjectRegistry,
    ProjectResourceManager,
)
from app.services.rag_service import RAGDiagnostics
from app.services.reference_corpus_service import (
    ReferenceCorpusHit,
    ReferenceCorpusService,
)
from app.services.style_guide_service import ContentType, StyleGuideService
from app.services.terminology_service import TerminologyService
from app.services.translation_pipeline import TranslationPipeline
from tests.pipeline_fakes import (
    FakeLLM,
    FakeRAG,
    FakeWebSearch,
)
from tests.pipeline_fakes import (
    make_pipeline as _make_pipeline,
)
from tests.pipeline_fakes import (
    write_min_project as _write_min_project,
)
from tests.pipeline_fakes import (
    write_project as _write_project,
)


def test_translate_single_happy_path():
    terms = [TermEntry(source="契丹", target="Khitan", category="势力")]
    refs = [
        RAGSearchResult(
            source="契丹来犯", target="The Khitan are attacking", score=0.92
        )
    ]

    pipe, _, _, llm = _make_pipeline(
        terms=terms,
        rag_results=refs,
        llm_response_fn=lambda msgs: "The Khitan are attacking the gate.",
    )
    result = asyncio.run(pipe.translate_single("契丹来犯门口"))

    assert result.status == "success"
    assert result.translation == "The Khitan are attacking the gate."
    assert any(t["source"] == "契丹" for t in result.terminology_used)
    assert result.rag_references and result.rag_references[0]["source"] == "契丹来犯"

    # 原文应原样进入 prompt，不再带占位符；术语和 RAG 都作为参考段出现
    user_msg = llm.calls[0][1]["content"]
    assert "«TERM_" not in user_msg
    assert "契丹来犯门口" in user_msg
    assert "术语参考" in user_msg
    assert "Khitan" in user_msg
    assert "契丹来犯" in user_msg


def test_translate_single_uses_project_resources_and_collection(tmp_path):
    projects = tmp_path / "projects"
    _write_project(
        projects,
        "wwm/zh-en",
        term_source="燕云",
        term_target="Where Winds Meet",
        style="WWM style",
        collection="wwm_corpus",
    )
    project_resources = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="wwm/zh-en")
    )
    rag = FakeRAG()
    llm = FakeLLM(response_fn=lambda msgs: "From Where Winds Meet.")
    pipe = TranslationPipeline(
        TerminologyService(),
        rag,
        StyleGuideService(),
        llm,
        project_resources=project_resources,
    )

    result = asyncio.run(pipe.translate_single("燕云来客", project_id="wwm/zh-en"))

    assert result.status == "success"
    assert result.terminology_used == [{"source": "燕云", "target": "Where Winds Meet"}]
    assert rag.collection_calls == ["wwm_corpus"]
    system_msg = llm.calls[0][0]["content"]
    assert "WWM style" in system_msg


def test_translate_single_uses_separate_local_reference_collection(tmp_path):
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
    raw_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    raw_profile["reference_qdrant_collection"] = "lom_reference_en_sparse_v1"
    raw_profile["reference_context"] = {"scene_chapter_map": {"scene.chapter34": [34]}}
    profile_path.write_text(
        json.dumps(raw_profile, ensure_ascii=False),
        encoding="utf-8",
    )
    project_resources = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="lom/zh-en")
    )

    class FakeReferenceCorpus:
        def __init__(self):
            self.calls = []

        async def search(self, query, **kwargs):
            self.calls.append((query, kwargs))
            return [
                ReferenceCorpusHit(
                    score=4.2,
                    chunk_id="lom.chapter.0001.chunk.002",
                    chapter_number=1,
                    chapter_title="Crimson",
                    line_start=100,
                    line_end=155,
                    text="Klein Moretti looked into the mirror.",
                    source_aliases=("克莱恩",),
                    client_terms=(),
                )
            ]

        render = staticmethod(ReferenceCorpusService.render)

    reference = FakeReferenceCorpus()
    rag = FakeRAG()
    llm = FakeLLM(response_fn=lambda msgs: "Klein returned.")
    pipe = TranslationPipeline(
        TerminologyService(),
        rag,
        StyleGuideService(),
        llm,
        project_resources=project_resources,
        reference_corpus_svc=reference,
    )

    result = asyncio.run(
        pipe.translate_single(
            "克莱恩回来了。",
            project_id="lom/zh-en",
            scene_id="scene.chapter34",
        )
    )

    assert result.status == "success"
    assert reference.calls[0][1]["collection"] == "lom_reference_en_sparse_v1"
    assert reference.calls[0][1]["required_source_aliases"] == ["克莱恩"]
    assert reference.calls[0][1]["chapter_numbers"] == {34}
    user_msg = llm.calls[0][1]["content"]
    assert "Lord.txt L100-L155" in user_msg
    assert "Klein Moretti looked into the mirror" in user_msg


def test_translate_single_project_language_pair_overrides_hardcoded_english(tmp_path):
    projects = tmp_path / "projects"
    _write_min_project(
        projects,
        "isekai/en-de",
        language_pair="EN-DE",
        source_lang="en",
        target_lang="de",
        collection="isekai_de_corpus",
    )
    project_resources = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="isekai/en-de")
    )
    rag = FakeRAG()
    llm = FakeLLM(response_fn=lambda msgs: "Deutsche Übersetzung.")
    pipe = TranslationPipeline(
        TerminologyService(),
        rag,
        StyleGuideService(),
        llm,
        project_resources=project_resources,
    )

    result = asyncio.run(
        pipe.translate_single("Village Elder", project_id="isekai/en-de")
    )

    assert result.status == "success"
    system_msg = llm.calls[0][0]["content"]
    user_msg = llm.calls[0][1]["content"]
    assert "源语言：English" in system_msg
    assert "目标语言：German" in system_msg
    assert "翻译为英文" not in system_msg
    assert "英文译文" not in user_msg
    assert "不要使用 em dash" not in user_msg
    assert "straight punctuation" not in user_msg
    assert "contraction" not in user_msg


def test_confidential_thai_profile_maps_language_and_blocks_web_search(tmp_path):
    projects = tmp_path / "projects"
    _write_min_project(
        projects,
        "synthetic-th/zh-th",
        language_pair="ZH-TH",
        source_lang="zh",
        target_lang="th",
        collection="synthetic_th_corpus",
        allow_web_search=False,
    )
    project_resources = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="synthetic-th/zh-th")
    )
    rag = FakeRAG(diagnostics=_weak_recall_diag())
    web = FakeWebSearch(results=_web_results())
    llm = FakeLLM(response_fn=lambda msgs: "คำแปล")
    pipe = TranslationPipeline(
        TerminologyService(),
        rag,
        StyleGuideService(),
        llm,
        web_search_svc=web,
        project_resources=project_resources,
    )

    result = asyncio.run(
        pipe.translate_single(
            "合成测试文本",
            project_id="synthetic-th/zh-th",
            enable_web_search=True,
        )
    )

    system_msg = llm.calls[0][0]["content"]
    assert "源语言：Chinese" in system_msg
    assert "目标语言：Thai" in system_msg
    assert rag.collection_calls == ["synthetic_th_corpus"]
    assert web.calls == []
    assert result.web_search_triggered is None


def test_confidential_profile_blocks_web_search_for_group_and_dialog(tmp_path):
    projects = tmp_path / "projects"
    _write_min_project(
        projects,
        "synthetic-th/zh-th",
        language_pair="ZH-TH",
        source_lang="zh",
        target_lang="th",
        collection="synthetic_th_corpus",
        allow_web_search=False,
    )
    project_resources = ProjectResourceManager(
        ProjectRegistry(projects_dir=projects, default_project="synthetic-th/zh-th")
    )
    web = FakeWebSearch(results=_web_results())
    llm = FakeLLM(response_fn=lambda msgs: "1. ก\n2. ข")
    pipe = TranslationPipeline(
        TerminologyService(),
        FakeRAG(diagnostics=_weak_recall_diag()),
        StyleGuideService(),
        llm,
        web_search_svc=web,
        project_resources=project_resources,
    )

    group = asyncio.run(
        pipe.translate_group(
            ["新词A", "新词B"],
            project_id="synthetic-th/zh-th",
            enable_web_search=True,
        )
    )
    dialog = asyncio.run(
        pipe.translate_dialog(
            ["新词1", "新词2"],
            ["甲", "乙"],
            project_id="synthetic-th/zh-th",
            enable_web_search=True,
        )
    )

    assert web.calls == []
    assert all(result.web_search_triggered is None for result in group + dialog)


def test_translate_single_no_term_match_skips_term_section():
    pipe, _, _, llm = _make_pipeline(
        terms=[TermEntry(source="契丹", target="Khitan")],
        llm_response_fn=lambda msgs: "ok",
    )
    asyncio.run(pipe.translate_single("一句完全无关的话。"))
    user_msg = llm.calls[0][1]["content"]
    assert "术语参考" not in user_msg


def test_translate_single_speech_prompt_softens_terms_and_self_reference():
    terms = [TermEntry(source="燕叽", target="Windtail")]
    pipe, _, _, llm = _make_pipeline(
        terms=terms, llm_response_fn=lambda msgs: "I got it."
    )

    asyncio.run(
        pipe.translate_single(
            "燕叽这就去看看！",
            content_type=ContentType.SPEECH,
        )
    )

    user_msg = llm.calls[0][1]["content"]
    assert "口语/剧情/邮件类文本" in user_msg
    assert "自称" in user_msg
    assert "第一人称" in user_msg
    assert "不要把术语表当作逐字替换表" in user_msg


def test_translate_single_functional_prompt_keeps_terms_strict_and_concise():
    terms = [TermEntry(source="燕云", target="Where Winds Meet")]
    pipe, _, _, llm = _make_pipeline(
        terms=terms, llm_response_fn=lambda msgs: "Task text."
    )

    asyncio.run(
        pipe.translate_single(
            "前往燕云完成任务",
            content_type=ContentType.QUEST_OBJECTIVE,
        )
    )

    user_msg = llm.calls[0][1]["content"]
    assert "功能性文本" in user_msg
    assert "术语一致性优先" in user_msg
    assert "句式短、清楚、可执行" in user_msg


def test_translate_single_quest_description_uses_contextual_prompt_rules():
    pipe, _, _, llm = _make_pipeline(
        llm_response_fn=lambda msgs: "Narrative quest text."
    )

    asyncio.run(
        pipe.translate_single(
            "暮色笼罩村庄，一阵低语从古井深处传来。",
            content_type=ContentType.QUEST_DESCRIPTION,
        )
    )

    user_msg = llm.calls[0][1]["content"]
    assert "按口语/剧情/邮件类文本处理" in user_msg
    assert "按功能性文本处理" not in user_msg


def test_translate_single_prompt_includes_wwm_feedback_hard_style_rules():
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda msgs: "ok")

    asyncio.run(
        pipe.translate_single("这……这可怎么好……", content_type=ContentType.STORY)
    )

    user_msg = llm.calls[0][1]["content"]
    assert "不要使用 em dash" in user_msg
    assert "中文省略号" in user_msg
    assert "straight punctuation" in user_msg


def test_translate_single_does_not_mutate_source_for_llm():
    """确认改造后不再做占位符替换：LLM 拿到的是原文。"""
    terms = [TermEntry(source="燕云", target="Yanyun")]
    pipe, _, _, llm = _make_pipeline(
        terms=terms, llm_response_fn=lambda msgs: "From Yanyun."
    )
    asyncio.run(pipe.translate_single("我从燕云来"))
    user_msg = llm.calls[0][1]["content"]
    assert "我从燕云来" in user_msg


def test_translate_single_llm_keeps_source_term_unchanged():
    """LLM 选择不采用术语译文时，pipeline 不再强制改写译文。"""
    terms = [TermEntry(source="契丹", target="Khitan")]
    pipe, *_ = _make_pipeline(
        terms=terms,
        llm_response_fn=lambda msgs: "The enemy is attacking.",
    )
    result = asyncio.run(pipe.translate_single("契丹来犯"))
    assert result.status == "success"
    # 不再有 [TERM_FIX_NEEDED] / 强制拼接
    assert result.translation == "The enemy is attacking."


def test_translate_single_empty_input_returns_error():
    pipe, *_ = _make_pipeline()
    result = asyncio.run(pipe.translate_single("   "))
    assert result.status == "error"
    assert result.error_msg == "empty input"


def test_translate_single_llm_fail_marks_error():
    from app.errors import TranslationError

    def boom(_):
        raise TranslationError("[ERROR: AI_FAIL] simulated")

    pipe, *_ = _make_pipeline(llm_response_fn=boom)
    result = asyncio.run(pipe.translate_single("hello"))
    assert result.status == "error"
    assert "[ERROR: AI_FAIL]" in result.translation


def test_translate_single_rag_disabled_skips_search():
    refs = [RAGSearchResult(source="X", target="Y", score=0.9)]
    pipe, _, rag, _ = _make_pipeline(rag_results=refs, llm_response_fn=lambda m: "ok")
    result = asyncio.run(pipe.translate_single("任意文本", enable_rag=False))
    assert result.status == "success"
    assert rag.calls == []
    assert result.rag_references is None


def test_translate_single_rag_failure_is_swallowed():
    pipe, *_ = _make_pipeline(
        rag_exc=RuntimeError("qdrant down"), llm_response_fn=lambda m: "ok"
    )
    result = asyncio.run(pipe.translate_single("任意文本"))
    assert result.status == "success"
    assert result.rag_references is None


def test_translate_single_tm_exact_match_can_skip_ai_translation():
    exact = RAGSearchResult(
        source="契丹来犯",
        target="The Khitan are attacking",
        score=1.0,
        status="Designer Reviewed",
    )
    rag = FakeRAG(exact_results_by_query={"契丹来犯": [exact]})
    llm = FakeLLM(response_fn=lambda m: "AI should not run")
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)

    result = asyncio.run(
        pipe.translate_single(
            "契丹来犯",
            content_type=ContentType.QUEST_DESCRIPTION,
            use_tm_exact_match=True,
        )
    )

    assert result.status == "success"
    assert result.translation == "The Khitan are attacking"
    assert result.translation_reason and "TM_EXACT_MATCH" in result.translation_reason
    assert result.tm_exact_match_used is True
    assert result.tm_exact_match_source == "契丹来犯"
    assert result.tm_exact_match_target == "The Khitan are attacking"
    assert result.tm_exact_match_status == "Designer Reviewed"
    assert result.tm_exact_match_score == 1.0
    assert result.rag_references == [
        {
            "source": "契丹来犯",
            "target": "The Khitan are attacking",
            "score": 1.0,
            "status": "Designer Reviewed",
        }
    ]
    assert rag.exact_calls == []
    assert rag.exact_batch_calls == [(["契丹来犯"], "default", 1)]
    assert llm.calls == []
    assert llm.classify_calls == []


def test_translate_single_tm_exact_match_default_keeps_ai_flow():
    exact = RAGSearchResult(
        source="契丹来犯", target="The Khitan are attacking", score=1.0
    )
    rag = FakeRAG(exact_results_by_query={"契丹来犯": [exact]})
    llm = FakeLLM(response_fn=lambda m: "AI translation")
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)

    result = asyncio.run(
        pipe.translate_single("契丹来犯", content_type=ContentType.QUEST_DESCRIPTION)
    )

    assert result.translation == "AI translation"
    assert result.tm_exact_match_used is False
    assert rag.exact_calls == []
    assert len(llm.calls) == 1


def test_translate_group_partial_tm_match_preserves_full_context():
    exact = RAGSearchResult(
        source="源1", target="TM target 1", score=1.0, status="Done"
    )
    rag = FakeRAG(exact_results_by_query={"源1": [exact]})

    def respond(messages):
        user_msg = messages[-1]["content"]
        if "整组翻译任务" in user_msg:
            return (
                '1. {"translation": "ignored AI target 1", "reason": "locked"}\n'
                '2. {"translation": "AI target 2", "reason": "AI"}'
            )
        return '{"translation": "AI target 2", "reason": "AI"}'

    llm = FakeLLM(response_fn=respond)
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)

    results = asyncio.run(
        pipe.translate_group(
            ["源1", "源2"],
            content_type=ContentType.UI,
            use_tm_exact_match=True,
        )
    )

    assert [r.translation for r in results] == ["TM target 1", "AI target 2"]
    assert [r.tm_exact_match_used for r in results] == [True, False]
    assert len(llm.calls) == 1
    user_msg = llm.calls[0][1]["content"]
    assert "源2" in user_msg
    assert "源1" in user_msg
    assert "已锁定 TM 译文" in user_msg
    assert "TM target 1" in user_msg
    assert rag.exact_calls == []
    assert rag.exact_batch_calls == [(["源1", "源2"], "default", 1)]


def test_translate_dialog_partial_tm_match_preserves_full_context():
    exact_by_query = {
        "前文": [
            RAGSearchResult(
                source="前文", target="TM previous", score=1.0, status="Done"
            )
        ],
        "后文": [
            RAGSearchResult(
                source="后文", target="TM following", score=1.0, status="Done"
            )
        ],
    }
    rag = FakeRAG(exact_results_by_query=exact_by_query)

    def respond(messages):
        user_msg = messages[-1]["content"]
        if "对话翻译任务" in user_msg:
            return (
                '1. {"translation": "ignored previous", "reason": "locked"}\n'
                '2. {"translation": "AI middle", "reason": "context"}\n'
                '3. {"translation": "ignored following", "reason": "locked"}'
            )
        return '{"translation": "AI middle", "reason": "no context"}'

    llm = FakeLLM(response_fn=respond)
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)

    results = asyncio.run(
        pipe.translate_dialog(
            ["前文", "需要上下文", "后文"],
            ["甲", "乙", "甲"],
            dialog_id="dialog-1",
            content_type=ContentType.SPEECH,
            use_tm_exact_match=True,
        )
    )

    assert [result.translation for result in results] == [
        "TM previous",
        "AI middle",
        "TM following",
    ]
    user_msg = llm.calls[0][1]["content"]
    assert "对话翻译任务" in user_msg
    assert all(source in user_msg for source in ["前文", "需要上下文", "后文"])
    assert "[乙] 需要上下文" in user_msg
    assert "已锁定 TM 译文" in user_msg
    assert "TM previous" in user_msg
    assert "TM following" in user_msg
    assert rag.exact_calls == []
    assert rag.exact_batch_calls == [(["前文", "需要上下文", "后文"], "default", 1)]


# ---------- 整组翻译路径 ----------


def test_translate_group_happy_path_parses_numbered_output():
    sources = ["活动【柿】获取", "活动【燕】获取", "活动【聆】获取"]
    response = (
        "1. Obtain from Event: Persimmon\n"
        "2. Obtain from Event: Swallow\n"
        "3. Obtain from Event: Echo"
    )
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: response)

    results = asyncio.run(pipe.translate_group(sources))

    assert len(results) == 3
    assert all(r.status == "success" for r in results)
    assert [r.translation for r in results] == [
        "Obtain from Event: Persimmon",
        "Obtain from Event: Swallow",
        "Obtain from Event: Echo",
    ]
    # 整组只发一次 LLM 调用（不算分类）
    assert len(llm.calls) == 1
    user_msg = llm.calls[0][1]["content"]
    assert "整组翻译任务" in user_msg
    assert "1. 活动【柿】获取" in user_msg
    assert "3. 活动【聆】获取" in user_msg
    # template hint 应该浮现
    assert "活动【" in user_msg and "】获取" in user_msg


def test_translate_group_includes_terminology_union():
    """整组路径应收集所有源文本的术语命中（去重并集）。"""
    terms = [
        TermEntry(source="柿业有成", target="Persimmon Success"),
        TermEntry(source="燕衔嘉礼", target="Swallow Brings Festive Rites"),
        TermEntry(source="活动", target="Event"),
    ]
    sources = ["活动【柿业有成】获取", "活动【燕衔嘉礼】获取"]
    response = "1. Obtained from Event: Persimmon Success\n2. Obtained from Event: Swallow Brings Festive Rites"
    pipe, _, _, llm = _make_pipeline(terms=terms, llm_response_fn=lambda m: response)

    results = asyncio.run(pipe.translate_group(sources))
    assert len(results) == 2

    user_msg = llm.calls[0][1]["content"]
    assert "术语参考" in user_msg
    # 三个术语全部出现（去重并集）
    assert "Persimmon Success" in user_msg
    assert "Swallow Brings Festive Rites" in user_msg
    assert "Event" in user_msg


def test_translate_group_includes_merged_rag_refs():
    """整组路径应对每句独立 RAG 检索后合并去重。"""
    refs_by_q = {
        "活动【柿】获取": [
            RAGSearchResult(
                source="活动【A】获取", target="Obtain from Event: A", score=0.9
            ),
        ],
        "活动【燕】获取": [
            RAGSearchResult(
                source="活动【B】获取", target="Obtain from Event: B", score=0.85
            ),
            RAGSearchResult(
                source="活动【A】获取", target="Obtain from Event: A", score=0.7
            ),
        ],
    }
    rag = FakeRAG(results_by_query=refs_by_q, top_k=3)
    term_svc = TerminologyService()
    style_svc = StyleGuideService()
    style_svc.load("test", filename="t.md")
    llm = FakeLLM(response_fn=lambda m: "1. T1\n2. T2")
    pipe = TranslationPipeline(term_svc, rag, style_svc, llm)

    results = asyncio.run(pipe.translate_group(["活动【柿】获取", "活动【燕】获取"]))
    assert len(results) == 2

    # RAG 被分别检索（并行）
    queries = [c[0] for c in rag.calls]
    assert "活动【柿】获取" in queries and "活动【燕】获取" in queries

    user_msg = llm.calls[0][1]["content"]
    assert "参考翻译" in user_msg
    # A 出现在两次检索结果中，去重后只出现一次；保留较高 score=0.9
    assert user_msg.count("活动【A】获取") == 1
    assert "活动【B】获取" in user_msg

    # 结果对象上 rag_references 字段也合并了
    refs_view = results[0].rag_references
    assert refs_view is not None
    keys = {(r["source"], r["target"]) for r in refs_view}
    assert ("活动【A】获取", "Obtain from Event: A") in keys
    assert ("活动【B】获取", "Obtain from Event: B") in keys


def test_translate_group_parse_failure_falls_back_to_singles():
    """LLM 输出无法解析为 N 行编号 → 回退逐句 translate_single。"""
    responses = iter(
        [
            "胡乱输出 没有编号",  # 整组调用
            "Single one",  # fallback 第 1 句
            "Single two",  # fallback 第 2 句
        ]
    )

    def respond(_msgs):
        return next(responses)

    pipe, _, _, llm = _make_pipeline(llm_response_fn=respond)
    results = asyncio.run(pipe.translate_group(["源1", "源2"]))

    assert len(results) == 2
    assert [r.translation for r in results] == ["Single one", "Single two"]
    # 1 次整组失败 + 2 次单句
    assert len(llm.calls) == 3


def test_translate_group_llm_error_falls_back_to_singles():
    from app.errors import TranslationError

    state = {"group_call_done": False}

    def respond(_msgs):
        if not state["group_call_done"]:
            state["group_call_done"] = True
            raise TranslationError("[ERROR: AI_FAIL] simulated group failure")
        return "fallback ok"

    pipe, _, _, _ = _make_pipeline(llm_response_fn=respond)
    results = asyncio.run(pipe.translate_group(["a", "b"]))

    assert len(results) == 2
    assert all(
        r.translation == "fallback ok" and r.status == "success" for r in results
    )


def test_translate_group_empty_source_falls_back():
    pipe, *_ = _make_pipeline(llm_response_fn=lambda m: "irrelevant")
    results = asyncio.run(pipe.translate_group(["a", "   "]))
    assert results[0].status == "success"
    assert results[1].status == "error"
    assert results[1].error_msg == "empty input"


def test_translate_group_single_source_delegates_to_translate_single():
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: "Hello")
    results = asyncio.run(pipe.translate_group(["你好"]))
    assert len(results) == 1
    assert results[0].translation == "Hello"
    # 不会走整组 prompt（只调用一次普通 translate）
    user_msg = llm.calls[0][1]["content"]
    assert "整组翻译任务" not in user_msg


def test_translate_group_parser_numbered_variants():
    """`1)` `1：` `1、` 都应该被接受。"""
    sources = ["a", "b", "c"]
    response = "1) Alpha\n2： Beta\n3、 Gamma"
    pipe, _, _, _ = _make_pipeline(llm_response_fn=lambda m: response)
    results = asyncio.run(pipe.translate_group(sources))
    assert [r.translation for r in results] == ["Alpha", "Beta", "Gamma"]


def test_translate_group_missing_one_line_triggers_fallback():
    """LLM 漏了一行 → 解析失败 → 回退。"""
    responses = iter(
        [
            "1. only-one-line",  # 整组：少了 2 行
            "fb-a",
            "fb-b",
            "fb-c",
        ]
    )
    pipe, *_ = _make_pipeline(llm_response_fn=lambda m: next(responses))
    results = asyncio.run(pipe.translate_group(["a", "b", "c"]))
    assert [r.translation for r in results] == ["fb-a", "fb-b", "fb-c"]


# ---------- 对话路径 ----------


def test_translate_dialog_happy_path_includes_speakers_in_prompt():
    sources = ["这是我的册子！", "可是出了什么事？", "当年她出宫时……"]
    speakers = ["若萍", "玩家", "若萍"]
    response = (
        "1. This is my booklet!\n"
        "2. Has something happened?\n"
        "3. Back when she left the palace..."
    )
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: response)

    results = asyncio.run(
        pipe.translate_dialog(
            sources,
            speakers,
            dialog_id="23600058",
            times=[None, 5.0, 15.0],
        )
    )

    assert len(results) == 3
    assert all(r.status == "success" for r in results)
    assert [r.translation for r in results] == [
        "This is my booklet!",
        "Has something happened?",
        "Back when she left the palace...",
    ]
    user_msg = llm.calls[0][1]["content"]
    assert "对话翻译任务" in user_msg
    assert "23600058" in user_msg  # dialog_id 注入
    assert "[若萍]" in user_msg and "[玩家]" in user_msg
    assert "1. [若萍]" in user_msg  # 行格式
    # time 不应进 prompt，避免被 LLM 当作行号回写
    assert "t=" not in user_msg


def test_translate_dialog_forwards_expanded_metadata_and_injects_selected_context():
    class SpyContext:
        def __init__(self):
            self.calls = []

        def render(self, sources, **kwargs):
            self.calls.append((list(sources), kwargs))
            return "Alice --trading_partner_of--> Bob\nvoice=bright and polite"

    class FakeProjectResources:
        def __init__(self):
            self.context = SpyContext()
            self.term_svc = TerminologyService()
            self.style_svc = StyleGuideService()
            self.profile_value = ProjectProfile(
                name="demo/zh-en", profile_dir=Path("demo/zh-en"), target_langs=("en",),
                game="Demo",
                language_pair="ZH-EN",
                source_lang="zh",
                target_lang="en",
                background="Demo background",
                qdrant_collection="demo_corpus",
                web_search_prefix=None,
                allow_web_search=False,
                vision_system_prompt=None,
            )

        def profile(self, _project_id):
            return self.profile_value

        def prompt_notes(self, _project_id):
            return ""

        def terminology(self, _project_id, *, target_lang):
            return self.term_svc

        def style_guide(self, _project_id, *, target_lang):
            return self.style_svc

        def project_context(self, _project_id):
            return self.context

    resources = FakeProjectResources()
    llm = FakeLLM(response_fn=lambda _messages: "1. Done.\n2. Understood.")
    pipe = TranslationPipeline(
        TerminologyService(),
        FakeRAG(),
        StyleGuideService(),
        llm,
        project_resources=resources,  # type: ignore[arg-type]
    )

    asyncio.run(
        pipe.translate_dialog(
            ["我已经带来了。", "那就成交。"],
            ["奥黛丽", "奥黛丽"],
            addressees=["阿尔杰", "阿尔杰"],
            dialog_id="chapter34",
            scene_ids=["scene.chapter34", "scene.chapter34"],
            relationship_stages=["founding_period", "founding_period"],
            scene_tones=["guarded", "guarded"],
            context_notes=["交易开始", "交易完成"],
            project_id="demo/zh-en",
            content_type=ContentType.SPEECH,
            enable_rag=False,
        )
    )

    sources, kwargs = resources.context.calls[0]
    assert sources == ["我已经带来了。", "那就成交。"]
    assert kwargs["speakers"] == ["奥黛丽", "奥黛丽"]
    assert kwargs["addressees"] == ["阿尔杰", "阿尔杰"]
    assert kwargs["dialog_id"] == "chapter34"
    assert kwargs["scene_ids"] == ["scene.chapter34", "scene.chapter34"]
    assert kwargs["relationship_stages"] == ["founding_period", "founding_period"]
    assert kwargs["scene_tones"] == ["guarded", "guarded"]
    assert kwargs["context_notes"] == ["交易开始", "交易完成"]
    user_msg = llm.calls[0][1]["content"]
    assert "项目结构化上下文" in user_msg
    assert "Alice --trading_partner_of--> Bob" in user_msg


def test_translate_dialog_parse_failure_marks_entire_segment_error():
    """LLM 输出无法对齐 → 整段标 error，不回退单句。"""
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: "胡乱输出 没有编号")

    results = asyncio.run(pipe.translate_dialog(["s1", "s2", "s3"], ["A", "B", "A"]))

    assert len(results) == 3
    assert all(r.status == "error" for r in results)
    assert all("DIALOG_PARSE_FAIL" in r.translation for r in results)
    # 仅一次 LLM 调用，不回退
    assert len(llm.calls) == 1


def test_translate_dialog_llm_error_marks_entire_segment_error():
    from app.errors import TranslationError

    def respond(_msgs):
        raise TranslationError("simulated llm fail")

    pipe, *_ = _make_pipeline(llm_response_fn=respond)
    results = asyncio.run(pipe.translate_dialog(["a", "b"], ["X", "Y"]))

    assert len(results) == 2
    assert all(r.status == "error" for r in results)
    assert all("DIALOG_LLM_FAIL" in r.translation for r in results)
    assert all("simulated llm fail" in (r.error_msg or "") for r in results)


def test_translate_dialog_single_line_delegates_to_single():
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: "Hello")
    results = asyncio.run(pipe.translate_dialog(["你好"], ["若萍"]))
    assert len(results) == 1
    assert results[0].translation == "Hello"
    user_msg = llm.calls[0][1]["content"]
    assert "对话翻译任务" not in user_msg


def test_translate_dialog_speaker_length_mismatch_raises():
    import pytest

    pipe, *_ = _make_pipeline(llm_response_fn=lambda m: "irrelevant")
    with pytest.raises(ValueError):
        asyncio.run(pipe.translate_dialog(["a", "b"], ["X"]))


def test_translate_dialog_accepts_non_1n_numbering():
    """回归：LLM 把游戏内部 time 数值当行号回写（如 11000-11005，跳过 11003），
    仅接受与输入完全匹配的时间码。"""
    sources = [
        "只那么点人能出去……哎……",
        "这……这可怎么好……",
        "我的也给你吧",
        "不行，抽到谁就是谁，和平日一样",
        "别哭，留下的也未必就……",
    ]
    speakers = [None, None, None, None, None]
    response = (
        "11000. Only so few can leave...\n"
        "11001. This... what shall we do...\n"
        "11002. Take mine as well\n"
        "11004. No - whoever draws, draws. Same as always\n"
        "11005. Don't weep. Those who stay..."
    )
    pipe, _, _, _ = _make_pipeline(llm_response_fn=lambda m: response)

    results = asyncio.run(
        pipe.translate_dialog(
            sources,
            speakers,
            dialog_id="13001585",
            times=[11000.0, 11001.0, 11002.0, 11004.0, 11005.0],
        )
    )

    assert len(results) == 5
    assert all(r.status == "success" for r in results)
    assert [r.translation for r in results] == [
        "Only so few can leave...",
        "This... what shall we do...",
        "Take mine as well",
        "No - whoever draws, draws. Same as always",
        "Don't weep. Those who stay...",
    ]


def test_translate_dialog_prompt_does_not_include_time():
    """time 仅用于排序，不应注入 prompt，避免 LLM 当行号。"""
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda m: "1. A\n2. B")
    asyncio.run(
        pipe.translate_dialog(["源1", "源2"], ["甲", "乙"], times=[11000.0, 11001.0])
    )
    user_msg = llm.calls[0][1]["content"]
    assert "11000" not in user_msg
    assert "t=" not in user_msg


def test_translate_dialog_wrong_line_count_still_fails():
    """LLM 漏 1 行 → 行数对不上 → 整段标 error。"""
    pipe, *_ = _make_pipeline(llm_response_fn=lambda m: "1. only-one")
    results = asyncio.run(pipe.translate_dialog(["a", "b", "c"], ["X", "Y", "Z"]))
    assert all(r.status == "error" for r in results)
    assert all("DIALOG_PARSE_FAIL" in r.translation for r in results)


# ---------- Web 搜索兜底（弱召回 + 术语未命中） ----------


def _weak_recall_diag() -> RAGDiagnostics:
    """触发条件全真：dense_top1<0.6 且 sparse_hits=0。"""
    return RAGDiagnostics(dense_top1=0.4, sparse_hits=0)


def _web_results() -> list[WebSearchResult]:
    return [
        WebSearchResult(
            title="新外观「凌霄破」",
            snippet="2026 赛季限定外观，源自燕云十六声世界观。",
            url="https://example.com/lingxiao",
            site_name="example.com",
            image_url="https://example.com/img.png",
        ),
    ]


def test_web_search_triggers_when_all_conditions_met():
    """术语 0 命中 + dense_top1<0.6 + sparse_hits=0 + enable_web_search=True → 调用 Bocha。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, llm = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "translated",
    )
    result = asyncio.run(
        pipe.translate_single("XX-2026赛季限定外观·凌霄破", enable_web_search=True)
    )
    assert result.status == "success"
    assert len(web.calls) == 1
    user_msg = llm.calls[0][1]["content"]
    assert "外部网络参考" in user_msg
    assert "凌霄破" in user_msg
    assert "example.com/img.png" in user_msg  # 图片 URL 也注入
    assert result.web_search_triggered is True
    assert (
        result.web_references
        and result.web_references[0]["title"] == "新外观「凌霄破」"
    )


def test_web_search_skipped_when_term_matched():
    """术语命中 → 不触发 web search（即使其他条件满足）。"""
    terms = [TermEntry(source="凌霄破", target="Lingxiao Strike")]
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, llm = _make_pipeline(
        terms=terms,
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("XX·凌霄破", enable_web_search=True))
    assert web.calls == []
    user_msg = llm.calls[0][1]["content"]
    assert "外部网络参考" not in user_msg


def test_web_search_skipped_when_sparse_hits_present():
    """sparse 有命中 → 不触发 web search。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, _ = _make_pipeline(
        diagnostics=RAGDiagnostics(dense_top1=0.4, sparse_hits=2),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert web.calls == []


def test_web_search_skipped_when_dense_above_threshold():
    """dense_top1 ≥ 阈值 → 不触发 web search。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, _ = _make_pipeline(
        diagnostics=RAGDiagnostics(dense_top1=0.8, sparse_hits=0),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert web.calls == []


def test_web_search_skipped_when_request_flag_false():
    """请求级 enable_web_search=False → 即使三条件全真也不触发。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    result = asyncio.run(pipe.translate_single("某条新词", enable_web_search=False))
    assert web.calls == []
    assert result.web_search_triggered is None
    assert result.web_references is None


def test_web_search_skipped_when_service_disabled():
    """web_search_svc.enabled=False → 不触发。"""
    web = FakeWebSearch(results=_web_results(), enabled=False)
    pipe, _, _, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert web.calls == []


def test_web_search_skipped_when_service_not_injected():
    """web_search_svc=None → 不触发，行为等同未启用。"""
    pipe, _, _, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=None,
        llm_response_fn=lambda m: "ok",
    )
    result = asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert result.status == "success"
    assert result.web_references is None


def test_web_search_failure_silently_degrades():
    """Web 搜索抛异常 → 翻译仍成功，web_references 为空。"""
    web = FakeWebSearch(raise_exc=RuntimeError("bocha exploded"))
    pipe, _, _, llm = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "translated",
    )
    result = asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert result.status == "success"
    assert result.web_search_triggered is True  # 试图触发了
    assert result.web_references is None  # 但没有结果（异常）
    user_msg = llm.calls[0][1]["content"]
    assert "外部网络参考" not in user_msg


def test_web_search_uses_search_with_diagnostics_path():
    """启用 web search 时 RAG 必须走 search_with_diagnostics 而不是普通 search。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, rag, _ = _make_pipeline(
        diagnostics=RAGDiagnostics(
            dense_top1=0.9, sparse_hits=2
        ),  # 不触发但走 diagnostics
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    assert len(rag.diag_calls) == 1
    assert web.calls == []  # 条件不满足，没触发


def test_web_search_group_path_uses_single_representative_query():
    """整组路径只对代表句发一次 web 搜索，结果整组共享。"""
    web = FakeWebSearch(results=_web_results())
    response = "1. T1\n2. T2\n3. T3"
    pipe, _, _, llm = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: response,
    )
    results = asyncio.run(
        pipe.translate_group(["新词A", "新词B", "新词C"], enable_web_search=True)
    )
    assert len(results) == 3
    assert len(web.calls) == 1  # 一次代表句调用，整组共享
    user_msg = llm.calls[0][1]["content"]
    assert "外部网络参考" in user_msg
    # 整组每个结果都带 web_references
    assert all(r.web_search_triggered is True for r in results)
    assert all(r.web_references for r in results)


def test_web_search_dialog_path_uses_single_representative_query():
    """对话路径同样只调一次 web 搜索。"""
    web = FakeWebSearch(results=_web_results())
    pipe, _, _, llm = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "1. A\n2. B\n3. C",
    )
    results = asyncio.run(
        pipe.translate_dialog(
            ["新词1", "新词2", "新词3"], ["甲", "乙", "甲"], enable_web_search=True
        )
    )
    assert len(results) == 3
    assert len(web.calls) == 1
    user_msg = llm.calls[0][1]["content"]
    assert "外部网络参考" in user_msg
    assert all(r.web_search_triggered is True for r in results)


def test_web_search_prompt_section_ordering():
    """术语 / RAG / web 三段并存时，web 段必须排在术语和 RAG 之后。"""
    # 术语会让 _should_trigger_web_search 短路 → 用 dense_top1<0.6 + 无术语
    web = FakeWebSearch(results=_web_results())
    refs = [RAGSearchResult(source="某句", target="some line", score=0.55)]
    pipe, _, _, llm = _make_pipeline(
        rag_results=refs,
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(pipe.translate_single("某条新词", enable_web_search=True))
    user_msg = llm.calls[0][1]["content"]
    # RAG 段应该在 web 段之前
    assert user_msg.index("参考翻译") < user_msg.index("外部网络参考")
    # web 段在待翻译文本之前
    assert user_msg.index("外部网络参考") < user_msg.index("待翻译文本")


def test_web_search_custom_threshold_overrides_default():
    """请求级 web_search_dense_threshold 可覆盖默认值。"""
    web = FakeWebSearch(results=_web_results())
    # dense_top1=0.5；默认阈值 0.6 → 触发；但若请求设 0.4 → 不触发
    pipe, _, _, _ = _make_pipeline(
        diagnostics=RAGDiagnostics(dense_top1=0.5, sparse_hits=0),
        web_search=web,
        web_search_dense_threshold=0.6,
        llm_response_fn=lambda m: "ok",
    )
    asyncio.run(
        pipe.translate_single(
            "某条新词", enable_web_search=True, web_search_dense_threshold=0.4
        )
    )
    assert web.calls == []  # 阈值放宽到 0.4，0.5 ≥ 0.4 → 不触发


def test_group_fallback_keeps_locked_rows_without_retrying_tm():
    exact = RAGSearchResult(source="源1", target="TM 1", score=1.0)
    for failure in ("bad numbering", "1. A\n1. B\n2. C"):
        rag = FakeRAG(exact_results_by_query={"源1": [exact]})
        responses = iter([failure, "AI 2"])
        llm = FakeLLM(response_fn=lambda _, responses=responses: next(responses))
        pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)
        results = asyncio.run(
            pipe.translate_group(
                ["源1", "源2"],
                content_type=ContentType.UI,
                enable_rag=False,
                use_tm_exact_match=True,
            )
        )
        assert [r.translation for r in results] == ["TM 1", "AI 2"]
        assert [r.tm_exact_match_used for r in results] == [True, False]
        assert rag.exact_batch_calls == [(["源1", "源2"], "default", 1)]
        assert len(llm.calls) == 2


def test_empty_or_invalid_structured_translation_is_never_successful():
    for raw in (
        " ",
        '{"translation": null}',
        '{"translation": " "}',
        '{"translation": []}',
        '{"reason": "no translation"}',
        '{"translation": "unfinished',
    ):
        pipe, *_ = _make_pipeline(llm_response_fn=lambda _, raw=raw: raw)
        result = asyncio.run(pipe.translate_single("源"))
        assert result.status == "error", raw


def test_invalid_dialog_translation_fails_segment_without_single_retry():
    pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda _: '1. OK\n2. {"translation":null}')
    results = asyncio.run(pipe.translate_dialog(["a", "b"], ["甲", "乙"]))
    assert [result.status for result in results] == ["error", "error"]
    assert len(llm.calls) == 1


def test_classification_prefers_specific_type_in_free_text():
    pipe, _, _, llm = _make_pipeline()
    llm.classify_fn = lambda _: "类型为外观描述。"
    result = asyncio.run(pipe.translate_single("一件衣服"))
    assert result.content_type == "外观描述"


def test_web_search_requires_completed_rag_diagnostics():
    for enabled, failure in [(False, None), (True, RuntimeError("offline"))]:
        web = FakeWebSearch()
        pipe, *_ = _make_pipeline(web_search=web, rag_exc=failure)
        result = asyncio.run(
            pipe.translate_single("新词", enable_rag=enabled, enable_web_search=True)
        )
        assert result.status == "success"
        assert result.web_search_triggered is False
        assert web.calls == []


def test_dialog_rag_reuses_representative_and_repeated_lines():
    web = FakeWebSearch()
    pipe, _, rag, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda _: "1. A\n2. B\n3. C",
    )
    results = asyncio.run(
        pipe.translate_dialog(
            ["同一句", "第二句", "同一句"],
            ["甲", "甲", "乙"],
            enable_web_search=True,
        )
    )
    assert [r.translation for r in results] == ["A", "B", "C"]
    assert sorted(q for q, *_ in rag.calls) == sorted(["同一句", "第二句"])
    assert rag.diag_calls == web.calls == ["同一句"]


def test_group_uses_template_only_for_diagnostics():
    web = FakeWebSearch()
    pipe, _, rag, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(),
        web_search=web,
        llm_response_fn=lambda _: "1. A\n2. B",
    )
    rag._by_query = {
        "购买…": [RAGSearchResult(source="模板", target="Template", score=1)],
        "购买甲": [RAGSearchResult(source="甲", target="A", score=0.9)],
    }
    results = asyncio.run(pipe.translate_group(["购买甲", "购买乙"], enable_web_search=True))
    assert rag.diag_calls == web.calls == ["购买…"]
    assert [ref["source"] for ref in results[0].rag_references] == ["甲"]


def test_term_match_skips_redundant_rag_diagnostics():
    web = FakeWebSearch()
    pipe, _, rag, _ = _make_pipeline(
        terms=[TermEntry(source="契丹", target="Khitan")],
        web_search=web,
        llm_response_fn=lambda _: "1. A\n2. B",
    )
    asyncio.run(pipe.translate_group(["契丹来犯", "契丹撤退"], enable_web_search=True))
    assert len(rag.calls) == 2
    assert rag.diag_calls == web.calls == []


def test_partial_library_failure_keeps_examples_without_external_search(monkeypatch):
    from dataclasses import replace

    web = FakeWebSearch()
    pipe, _, rag, _ = _make_pipeline(web_search=web)
    project = pipe._resolve_project(None, None, source_lang="zh", target_lang="en")
    project = replace(project, rag_collections=("available", "offline"))
    monkeypatch.setattr(pipe, "_resolve_project", lambda *args, **kwargs: project)

    async def search(query, *, collection, **kwargs):
        if collection == "offline":
            raise RuntimeError("offline")
        return [RAGSearchResult(source=query, target="example", score=0.42)], _weak_recall_diag()

    monkeypatch.setattr(rag, "search_with_diagnostics", search)
    result = asyncio.run(pipe.translate_single("示例", enable_web_search=True))
    assert result.rag_references[0]["target"] == "example"
    assert "部分参考资料读取失败" in result.translation_reason
    assert result.web_search_triggered is False
    assert not web.calls


def test_source_cell_continuations_do_not_create_extra_prompt_rows():
    source = "第一段\n2. 第二段"
    for dialog in (False, True):
        pipe, _, _, llm = _make_pipeline(llm_response_fn=lambda _: '1. {"translation":"A\\n2. B"}\n2. C')
        if dialog:
            rows = asyncio.run(pipe.translate_dialog([source, "丙"], ["甲", "乙"], enable_rag=False))
        else:
            rows = asyncio.run(pipe.translate_group([source, "丙"], enable_rag=False))
        assert rows[0].translation == "A\n2. B"
        prompt = llm.calls[0][-1]["content"]
        assert "第一段\\n2. 第二段" in prompt
        assert "\n2. 第二段" not in prompt


def test_tm_never_reuses_a_different_source_from_the_result_map():
    wrong = RAGSearchResult(source="再见", target="Goodbye", score=1.0)
    rag = FakeRAG(exact_results_by_query={"你好": [wrong]})
    llm = FakeLLM(lambda _: "Hello")
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)
    result = asyncio.run(pipe.translate_single("你好", use_tm_exact_match=True))
    assert result.translation == "Hello"
    assert not result.tm_exact_match_used


def test_tm_uses_first_valid_candidate_for_each_rows_protected_tokens():
    source = "获得 X"
    rag = FakeRAG(exact_results_by_query={source: [
        RAGSearchResult(source=source, target="Received", score=1.0),
        RAGSearchResult(source=source, target="Received X", context="任务奖励", score=1.0),
    ]})
    llm = FakeLLM(lambda _: "1. fallback\n2. fallback X")
    pipe = TranslationPipeline(TerminologyService(), rag, StyleGuideService(), llm)
    results = asyncio.run(pipe.translate_group(
        [source, source], protected_tokens=[[], ["X"]], use_tm_exact_match=True
    ))
    assert all(row.tm_exact_match_used for row in results)
    assert [row.translation for row in results] == ["Received", "Received X"]
    assert results[1].rag_references[0]["context"] == "任务奖励"
    assert not llm.calls


def test_tm_uses_valid_entry_in_next_library_before_ai_fallback(monkeypatch):
    from dataclasses import replace

    pipe, _, rag, llm = _make_pipeline()
    project = replace(pipe._resolve_project(None, None, source_lang="zh", target_lang="en"), rag_collections=("bad", "valid"))
    monkeypatch.setattr(pipe, "_resolve_project", lambda *args, **kwargs: project)

    async def lookup(sources, *, collection, **kwargs):
        value = "Hello" if collection == "bad" else "Hello {name}"
        return {s: [RAGSearchResult(source=s, target=value, score=1.0)] for s in sources}

    monkeypatch.setattr(rag, "find_exact_source_matches_many", lookup)
    result = asyncio.run(pipe.translate_single("你好 {name}", use_tm_exact_match=True))
    assert result.tm_exact_match_used
    assert result.translation == "Hello {name}"
    assert not llm.calls


def test_references_preserve_context_without_injecting_numbered_prompt_lines():
    ref = RAGSearchResult(
        source="空\n3. 其他", target="Void\n4. second", context="奖池\n5. 补充", score=0.9
    )
    pipe, _, _, llm = _make_pipeline(rag_results=[ref])
    result = asyncio.run(pipe.translate_single("获得空"))
    user_prompt = llm.calls[-1][-1]["content"]
    assert "奖池" in user_prompt
    assert not any(f"\n{i}. " in user_prompt for i in (3, 4, 5))
    assert result.rag_references[0]["context"] == ref.context


def test_optional_vision_failure_keeps_web_text_and_original_translation():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    pipe, _, _, llm = _make_pipeline(
        diagnostics=_weak_recall_diag(), web_search=FakeWebSearch(results=_web_results())
    )
    pipe.vision_svc = SimpleNamespace(analyze_image=AsyncMock(side_effect=OSError("offline")))
    result = asyncio.run(pipe.translate_single("凌霄破", enable_web_search=True))
    assert result.status == "success"
    assert result.web_search_triggered
    assert "赛季限定外观" in llm.calls[-1][-1]["content"]


def test_secondary_query_partial_library_failure_also_blocks_external_search(monkeypatch):
    from dataclasses import replace

    web = FakeWebSearch()
    pipe, _, rag, _ = _make_pipeline(
        diagnostics=_weak_recall_diag(), web_search=web, llm_response_fn=lambda _: "1. A\n2. B"
    )
    project = pipe._resolve_project(None, None, source_lang="zh", target_lang="en")
    project = replace(project, rag_collections=("available", "offline"))
    monkeypatch.setattr(pipe, "_resolve_project", lambda *args, **kwargs: project)

    async def search(query, *, collection, **kwargs):
        if collection == "offline":
            raise RuntimeError("offline")
        return [RAGSearchResult(source=query, target="example", score=0.42)]

    monkeypatch.setattr(rag, "search", search)
    results = asyncio.run(pipe.translate_dialog(["甲", "乙"], speakers=["A", "B"], enable_web_search=True))
    assert "部分参考资料读取失败" in results[0].translation_reason
    assert not web.calls


@pytest.mark.parametrize("state", ["disabled", "deleted"])
def test_project_reference_collection_respects_registry_state(tmp_path, monkeypatch, state):
    from unittest.mock import AsyncMock

    from app.services import rag_library_service as libraries

    projects = tmp_path / "projects"
    registry = libraries.RAGLibraryRegistry(tmp_path / "libraries.json")
    monkeypatch.setattr(libraries, "get_rag_library_registry", lambda: registry)
    library, _ = registry.register_collection(name="Reference", collection="reference")
    _write_project(projects, "sample/zh-en", term_source="月", term_target="Moon",
                   style="Demo", collection="default")
    path = projects / "sample/zh-en/profile.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "reference_qdrant_collection": "reference"}))
    reference = AsyncMock(spec=ReferenceCorpusService)
    reference.render = ReferenceCorpusService.render
    reference.search.return_value = []
    pipe = TranslationPipeline(
        TerminologyService(), FakeRAG(), StyleGuideService(), FakeLLM(response_fn=lambda _: "Moon"),
        project_resources=ProjectResourceManager(ProjectRegistry(projects)), reference_corpus_svc=reference,
    )
    assert asyncio.run(pipe.translate_single("月", project_id="sample/zh-en")).status == "success"
    reference.search.assert_awaited_once()
    reference.search.reset_mock()
    if state == "disabled":
        registry.update(library.id, disabled=True)
    else:
        registry.delete(library.id)
    assert asyncio.run(pipe.translate_single("月", project_id="sample/zh-en")).status == "success"
    reference.search.assert_not_awaited()
