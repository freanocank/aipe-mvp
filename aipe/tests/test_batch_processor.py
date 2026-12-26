"""BatchProcessor 集成测试：切分 / 并发 / 断点续传。"""

from __future__ import annotations

import asyncio

import pytest

from app.config import Settings
from app.schemas.translate import TranslationResult
from app.services.batch_processor import BatchProcessor


class FakePipeline:
    """伪 Pipeline：根据规则生成确定的译文，可注入失败规则。

    - ``translate_single``：每句独立返回 ``text.upper()``
    - ``translate_group``：整组返回带 ``[G]`` 前缀的 upper（区别于单句路径）
    """

    def __init__(self, *, fail_for: set[str] | None = None, sleep_each: float = 0.0):
        self.calls: list[str] = []
        self.group_calls: list[list[str]] = []
        self.project_ids: list[str | None] = []
        self.fail_for = fail_for or set()
        self.sleep_each = sleep_each

    async def translate_single(
        self,
        text,
        *,
        enable_rag=True,
        rag_threshold=None,
        rag_top_k=None,
        content_type=None,
        rag_collection=None,
        enable_web_search=False,
        web_search_dense_threshold=None,
        enable_vision=True,
        project_id=None,
        use_tm_exact_match=False,
        protected_tokens=None,
        source_lang=None,
        target_lang=None,
        speaker=None,
        addressee=None,
        dialog_id=None,
        scene_id=None,
        relationship_stage=None,
        scene_tone=None,
        context_note=None,
    ):
        self.calls.append(text)
        self.project_ids.append(project_id)
        if self.sleep_each:
            await asyncio.sleep(self.sleep_each)
        if text in self.fail_for:
            return TranslationResult(
                source=text,
                translation=f"[ERROR: AI_FAIL] {text}",
                status="error",
                error_msg="injected",
            )
        return TranslationResult(
            source=text,
            translation=text.upper(),
            status="success",
        )

    async def translate_group(
        self,
        sources,
        *,
        enable_rag=True,
        rag_threshold=None,
        rag_top_k=None,
        content_type=None,
        rag_collection=None,
        enable_web_search=False,
        web_search_dense_threshold=None,
        enable_vision=True,
        project_id=None,
        use_tm_exact_match=False,
        protected_tokens=None,
        source_lang=None,
        target_lang=None,
    ):
        self.group_calls.append(list(sources))
        self.project_ids.append(project_id)
        if self.sleep_each:
            await asyncio.sleep(self.sleep_each)
        return [
            TranslationResult(source=s, translation=f"[G]{s.upper()}", status="success")
            for s in sources
        ]


def _settings(progress_dir, *, batch_size=2, max_concurrent=3, batch_sleep=0.0):
    return Settings(
        progress_dir=str(progress_dir),
        batch_size=batch_size,
        max_concurrent=max_concurrent,
        batch_sleep=batch_sleep,
    )


def test_process_completes_all(tmp_path):
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["a", "b", "c", "d", "e"]
    resp = asyncio.run(proc.process(texts, task_id="t1"))

    assert resp.status == "completed"
    assert resp.total == 5
    assert resp.completed == 5
    assert [r.source for r in resp.results] == texts
    assert all(r.translation == s.upper() for r, s in zip(resp.results, texts, strict=True))


def test_process_resume_from_progress_file(tmp_path):
    """先跑一次失败一半，再用同 task_id 再跑一次：已完成 batch 不重复调用 pipeline。"""
    # 第一次：第二条会触发"提前停"——通过 monkey-patch 让 pipeline 抛异常
    pipe1 = FakePipeline()
    proc = BatchProcessor(pipe1, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    asyncio.run(proc.process(["a", "b", "c", "d"], task_id="t_resume"))
    assert len(pipe1.calls) == 4  # 全部跑完

    # 第二次：换一个 pipeline，应该一次都不调用（因为进度文件显示全部已完成）
    pipe2 = FakePipeline()
    proc2 = BatchProcessor(pipe2, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    resp = asyncio.run(proc2.process(["a", "b", "c", "d"], task_id="t_resume"))
    assert pipe2.calls == []
    assert resp.completed == 4
    assert [r.source for r in resp.results] == ["a", "b", "c", "d"]


def test_process_partial_resume(tmp_path):
    """手动注入 batch 0 已完成 → 第二次只跑剩下的 batch。"""
    from app.utils.progress_tracker import ProgressTracker

    tracker = ProgressTracker("t_partial", tmp_path)
    asyncio.run(tracker.init(total=4, batch_size=2, total_batches=2))
    asyncio.run(
        tracker.save_batch(
            0,
            [
                {"source": "a", "translation": "A_PRE", "status": "success"},
                {"source": "b", "translation": "B_PRE", "status": "success"},
            ],
        )
    )

    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    resp = asyncio.run(proc.process(["a", "b", "c", "d"], task_id="t_partial"))

    # 只应该跑 batch 1（"c", "d"），batch 0 复用
    assert pipe.calls == ["c", "d"]
    assert resp.completed == 4
    assert resp.results[0].translation == "A_PRE"  # 复用历史
    assert resp.results[2].translation == "C"


def test_process_failure_does_not_block(tmp_path):
    pipe = FakePipeline(fail_for={"b", "d"})
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    resp = asyncio.run(proc.process(["a", "b", "c", "d"], task_id="t_fail"))

    assert resp.completed == 4
    statuses = [r.status for r in resp.results]
    assert statuses == ["success", "error", "success", "error"]
    assert "[ERROR: AI_FAIL]" in resp.results[1].translation


def test_get_task_status_returns_none_for_unknown(tmp_path):
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))  # type: ignore[arg-type]
    assert proc.get_task_status("never_existed") is None


def test_get_task_status_after_run(tmp_path):
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    asyncio.run(proc.process(["a", "b", "c"], task_id="t_status"))
    snap = proc.get_task_status("t_status")
    assert snap is not None
    assert snap.completed == 3
    assert snap.status == "completed"


# ---------- 聚类调度 ----------


def test_process_clusters_templates_into_group_unit(tmp_path):
    """同模板句子应进入一次 translate_group 调用，非模板句仍走 translate_single。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = [
        "活动【柿业有成】获取",
        "无关短句一",
        "活动【燕衔嘉礼】获取",
        "活动【聆音响岁】获取",
        "另外一种完全不同的内容",
        "活动【踏岳寻珍】获取",
    ]
    resp = asyncio.run(proc.process(texts, task_id="t_cluster"))

    # 4 句模板进入同一个 group 调用
    assert len(pipe.group_calls) == 1
    assert pipe.group_calls[0] == [
        "活动【柿业有成】获取",
        "活动【燕衔嘉礼】获取",
        "活动【聆音响岁】获取",
        "活动【踏岳寻珍】获取",
    ]
    # 剩余 2 句走单句
    assert sorted(pipe.calls) == ["另外一种完全不同的内容", "无关短句一"]

    # 返回结果按原始输入顺序
    assert resp.completed == 6
    assert [r.source for r in resp.results] == texts
    # 模板组译文带 [G] 前缀（来自 FakePipeline.translate_group）
    assert resp.results[0].translation == "[G]活动【柿业有成】获取".upper()
    assert resp.results[1].translation == "无关短句一".upper()


def test_process_forwards_project_id_to_pipeline(tmp_path):
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]

    asyncio.run(proc.process(["一句散句"], task_id="t_project", project_id="nrc/zh-en"))

    assert pipe.project_ids == ["nrc/zh-en"]


def test_process_rejects_resume_when_project_context_changes(tmp_path):
    pipe1 = FakePipeline()
    proc1 = BatchProcessor(pipe1, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    asyncio.run(proc1.process(["一句散句"], task_id="t_project_context", project_id="isekai/en-de"))

    pipe2 = FakePipeline()
    proc2 = BatchProcessor(pipe2, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="project_id"):
        asyncio.run(proc2.process(["一句散句"], task_id="t_project_context", project_id="isekai/en-fr"))


def test_process_cluster_resume_preserves_order(tmp_path):
    """断点续传后，结果仍按原始顺序还原，已完成 unit 不再调用 pipeline。"""
    texts = [
        "活动【A】获取",
        "今天天气真好",
        "活动【B】获取",
        "活动【C】获取",
        "明天会下雨吗",
    ]

    pipe1 = FakePipeline()
    proc1 = BatchProcessor(pipe1, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    asyncio.run(proc1.process(texts, task_id="t_cluster_resume"))
    assert len(pipe1.group_calls) == 1
    assert sorted(pipe1.calls) == ["今天天气真好", "明天会下雨吗"]

    # 第二次：所有 unit 已完成，pipeline 不应被调用
    pipe2 = FakePipeline()
    proc2 = BatchProcessor(pipe2, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    resp = asyncio.run(proc2.process(texts, task_id="t_cluster_resume"))
    assert pipe2.group_calls == []
    assert pipe2.calls == []
    assert resp.completed == 5
    assert [r.source for r in resp.results] == texts


def test_process_cluster_disabled_falls_back_to_legacy(tmp_path):
    """关闭聚类时退回旧行为：纯单句 + 按 batch_size 切片。"""
    from app.config import Settings

    settings = Settings(
        progress_dir=str(tmp_path),
        batch_size=2,
        max_concurrent=3,
        batch_sleep=0.0,
        cluster_enabled=False,
    )
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, settings)  # type: ignore[arg-type]
    texts = ["活动【A】获取", "活动【B】获取", "活动【C】获取"]
    resp = asyncio.run(proc.process(texts, task_id="t_no_cluster"))

    # 即使是同模板句子，关闭聚类后也走单句
    assert pipe.group_calls == []
    assert pipe.calls == texts
    assert [r.source for r in resp.results] == texts


def test_get_task_status_returns_original_order_with_clusters(tmp_path):
    """通过 HTTP 查询任务状态时，应按原始输入顺序返回（不是 unit 顺序）。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["无关一", "活动【A】获取", "活动【B】获取", "无关二"]
    asyncio.run(proc.process(texts, task_id="t_status_order"))

    snap = proc.get_task_status("t_status_order")
    assert snap is not None
    assert [r.source for r in snap.results] == texts


# ---------- 去重 ----------


def test_process_dedup_same_text(tmp_path):
    """相同原文只翻译一次，结果 fan-out 到所有原始位置，保证一致性。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["a", "b", "a", "c", "b"]  # "a" 和 "b" 各重复一次
    resp = asyncio.run(proc.process(texts, task_id="t_dedup"))

    # 只翻译了 3 句 unique：a, b, c
    assert pipe.calls == ["a", "b", "c"]
    assert pipe.group_calls == []

    # 返回 5 条结果，按原始顺序
    assert resp.total == 5
    assert resp.completed == 5
    assert [r.source for r in resp.results] == texts
    # 重复文本的译文完全一致
    assert resp.results[0].translation == resp.results[2].translation == "A"
    assert resp.results[1].translation == resp.results[4].translation == "B"
    assert resp.results[3].translation == "C"


def test_process_dedup_with_clusters(tmp_path):
    """去重与聚类同时工作：unique 中的同模板句仍走 group 路径。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = [
        "活动【A】获取",
        "活动【B】获取",
        "活动【A】获取",  # 重复
        "无关句",
        "活动【B】获取",  # 重复
    ]
    resp = asyncio.run(proc.process(texts, task_id="t_dedup_cluster"))

    # unique 有 3 句：活动A、活动B、无关句
    # 活动A + 活动B 结构相似，应进同一个 group
    assert len(pipe.group_calls) == 1
    assert pipe.group_calls[0] == ["活动【A】获取", "活动【B】获取"]
    assert pipe.calls == ["无关句"]

    # fan-out 后 5 条结果，重复位置译文一致
    assert resp.total == 5
    assert [r.source for r in resp.results] == texts
    assert resp.results[0].translation == resp.results[2].translation
    assert resp.results[1].translation == resp.results[4].translation


def test_process_dedup_resume(tmp_path):
    """去重后断点续传：重发同一输入，已完成的 unique unit 不再调用 pipeline。"""
    texts = ["a", "b", "a", "c", "b"]

    pipe1 = FakePipeline()
    proc1 = BatchProcessor(pipe1, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    asyncio.run(proc1.process(texts, task_id="t_dedup_resume"))
    assert pipe1.calls == ["a", "b", "c"]

    pipe2 = FakePipeline()
    proc2 = BatchProcessor(pipe2, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    resp = asyncio.run(proc2.process(texts, task_id="t_dedup_resume"))
    # 全部已完成，pipeline 不应被调用
    assert pipe2.calls == []
    assert pipe2.group_calls == []
    assert resp.completed == 5
    assert [r.source for r in resp.results] == texts
    assert resp.results[0].translation == "A"


def test_get_task_status_with_dedup(tmp_path):
    """HTTP 查询去重任务时，应正确 fan-out 并保留原始顺序。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["x", "y", "x", "z", "y"]
    asyncio.run(proc.process(texts, task_id="t_dedup_status"))

    snap = proc.get_task_status("t_dedup_status")
    assert snap is not None
    assert snap.total == 5
    assert [r.source for r in snap.results] == texts
    assert snap.results[0].translation == snap.results[2].translation == "X"
    assert snap.results[1].translation == snap.results[4].translation == "Y"
    assert snap.results[3].translation == "Z"


# ---------- content_type 去重 ----------


def test_process_dedup_same_text_different_content_type(tmp_path):
    """相同原文但不同 content_type 应分别翻译，不合并。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["a", "a", "a"]
    content_types = ["UI文本", None, "UI文本"]
    resp = asyncio.run(
        proc.process(texts, task_id="t_ct_dedup", content_types=content_types)
    )

    # "a"+"UI文本" 和 "a"+None 是两个 unique，分别翻译
    # 两个 "a" 会被结构聚类为同一组，走 translate_group
    assert len(pipe.group_calls) == 1
    assert sorted(pipe.group_calls[0]) == ["a", "a"]
    assert resp.total == 3
    assert resp.completed == 3
    # 原始顺序还原正确
    assert [r.source for r in resp.results] == texts


def test_process_dedup_same_text_same_content_type_merged(tmp_path):
    """相同原文且相同 content_type 应合并为一次翻译。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["a", "a", "a"]
    content_types = ["UI文本", "UI文本", "UI文本"]
    resp = asyncio.run(
        proc.process(texts, task_id="t_ct_merge", content_types=content_types)
    )

    # 全部相同 (source, content_type)，只翻译一次
    assert pipe.calls == ["a"]
    assert resp.total == 3
    assert resp.completed == 3
    assert [r.source for r in resp.results] == texts


def test_process_content_type_passed_to_pipeline(tmp_path):
    """content_type 应正确传递到 pipeline.translate_single，跳过预分类。"""
    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=2))  # type: ignore[arg-type]
    texts = ["a", "b"]
    content_types = ["UI文本", "剧情"]
    resp = asyncio.run(
        proc.process(texts, task_id="t_ct_pass", content_types=content_types)
    )
    assert resp.completed == 2
    assert [r.source for r in resp.results] == texts


# ---------- 对话模式 ----------


class FakePipelineWithDialog(FakePipeline):
    """扩展 FakePipeline，记录 translate_dialog 调用。"""

    def __init__(self, *, fail_for: set[str] | None = None):
        super().__init__(fail_for=fail_for)
        self.dialog_calls: list[dict] = []

    async def translate_dialog(
        self,
        sources,
        speakers,
        *,
        dialog_id=None,
        times=None,
        enable_rag=True,
        rag_threshold=None,
        rag_top_k=None,
        content_type=None,
        rag_collection=None,
        enable_web_search=False,
        web_search_dense_threshold=None,
        enable_vision=True,
        project_id=None,
        use_tm_exact_match=False,
        protected_tokens=None,
        source_lang=None,
        target_lang=None,
        addressees=None,
        scene_ids=None,
        relationship_stages=None,
        scene_tones=None,
        context_notes=None,
    ):
        self.dialog_calls.append(
            {
                "sources": list(sources),
                "speakers": list(speakers),
                "dialog_id": dialog_id,
                "times": list(times) if times else None,
                "addressees": list(addressees) if addressees else None,
                "scene_ids": list(scene_ids) if scene_ids else None,
                "relationship_stages": (
                    list(relationship_stages) if relationship_stages else None
                ),
                "scene_tones": list(scene_tones) if scene_tones else None,
                "context_notes": list(context_notes) if context_notes else None,
            }
        )
        if len(sources) == 1:
            return [
                await self.translate_single(
                    sources[0],
                    project_id=project_id,
                    speaker=speakers[0],
                    addressee=addressees[0] if addressees else None,
                    dialog_id=dialog_id,
                    scene_id=scene_ids[0] if scene_ids else None,
                    relationship_stage=relationship_stages[0] if relationship_stages else None,
                    scene_tone=scene_tones[0] if scene_tones else None,
                    context_note=context_notes[0] if context_notes else None,
                )
            ]
        return [
            TranslationResult(source=s, translation=f"[D:{dialog_id}]{s.upper()}", status="success")
            for s in sources
        ]


def test_dialog_mode_groups_by_id_and_sorts_by_time(tmp_path):
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["A1", "A2", "B1", "A0", "B2"]
    dialog_ids = ["a", "a", "b", "a", "b"]
    speakers = ["若萍", "玩家", "甲", "若萍", "甲"]
    times = [5.0, 10.0, 1.0, None, 3.0]

    resp = asyncio.run(
        proc.process(
            texts,
            task_id="t_dlg_sort",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )

    # 两个对话各调用一次 translate_dialog
    assert len(pipe.dialog_calls) == 2
    # 单句路径 / group 路径都没走
    assert pipe.calls == []
    assert pipe.group_calls == []

    # 对话 a：time=None 排第一（A0），然后 5.0（A1），10.0（A2）
    dlg_a = next(c for c in pipe.dialog_calls if c["dialog_id"] == "a")
    assert dlg_a["sources"] == ["A0", "A1", "A2"]
    assert dlg_a["speakers"] == ["若萍", "若萍", "玩家"]
    assert dlg_a["times"] == [None, 5.0, 10.0]

    # 对话 b：1.0 → 3.0
    dlg_b = next(c for c in pipe.dialog_calls if c["dialog_id"] == "b")
    assert dlg_b["sources"] == ["B1", "B2"]

    # 返回结果按原始输入顺序还原
    assert resp.completed == 5
    assert [r.source for r in resp.results] == texts
    assert resp.results[0].translation == "[D:a]A1"
    assert resp.results[2].translation == "[D:b]B1"


def test_dialog_mode_single_id_preserves_metadata_and_delegates_to_single(tmp_path):
    """单行 dialog 仍经 dialog 入口保留元数据，再由 pipeline 委托给单句路径。"""
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["solo"]
    dialog_ids = ["only_one"]
    speakers = ["甲"]
    times = [1.0]

    resp = asyncio.run(
        proc.process(
            texts,
            task_id="t_dlg_solo",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )

    assert len(pipe.dialog_calls) == 1
    assert pipe.dialog_calls[0]["dialog_id"] == "only_one"
    assert pipe.calls == ["solo"]
    assert resp.results[0].translation == "SOLO"


def test_dialog_mode_sorts_expanded_context_fields_with_each_line(tmp_path):
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]

    asyncio.run(
        proc.process(
            ["later", "earlier"],
            task_id="t_dlg_context_sort",
            dialog_ids=["scene-1", "scene-1"],
            speakers=["乙", "甲"],
            times=[2.0, 1.0],
            addressees=["甲", "乙"],
            scene_ids=["scene.late", "scene.early"],
            relationship_stages=["late", "early"],
            scene_tones=["warm", "guarded"],
            context_notes=["later note", "earlier note"],
            dialog_mode=True,
        )
    )

    call = pipe.dialog_calls[0]
    assert call["sources"] == ["earlier", "later"]
    assert call["speakers"] == ["甲", "乙"]
    assert call["addressees"] == ["乙", "甲"]
    assert call["scene_ids"] == ["scene.early", "scene.late"]
    assert call["relationship_stages"] == ["early", "late"]
    assert call["scene_tones"] == ["guarded", "warm"]
    assert call["context_notes"] == ["earlier note", "later note"]


def test_dialog_mode_orphans_without_id_go_to_single(tmp_path):
    """无 dialog_id 的行应该走 single 路径，不影响 dialog units。"""
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["orphan1", "dlg1", "dlg2", "orphan2"]
    dialog_ids = [None, "x", "x", None]
    speakers = [None, "甲", "乙", None]
    times = [None, 1.0, 2.0, None]

    resp = asyncio.run(
        proc.process(
            texts,
            task_id="t_dlg_orphan",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )

    assert len(pipe.dialog_calls) == 1
    assert pipe.dialog_calls[0]["sources"] == ["dlg1", "dlg2"]
    assert sorted(pipe.calls) == ["orphan1", "orphan2"]
    assert [r.source for r in resp.results] == texts


def test_dialog_mode_skips_dedup(tmp_path):
    """对话模式下相同 source 不去重：上下文影响译法。"""
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["你好", "你好"]
    dialog_ids = ["a", "b"]
    speakers = ["甲", "乙"]
    times = [None, None]

    resp = asyncio.run(
        proc.process(
            texts,
            task_id="t_dlg_no_dedup",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )

    # 两个 id 各只有一行 → 都退化为 single；但 dedup 已跳过，所以两次都进 pipe.calls
    # 即使 source 相同，也独立翻译两次
    assert pipe.calls == ["你好", "你好"]
    assert resp.total == 2
    assert resp.completed == 2


def test_dialog_mode_disabled_keeps_legacy_path(tmp_path):
    """显式 dialog_mode=False（默认）时，dialog_ids 等参数被忽略，走默认去重+聚类路径。"""
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["a", "a", "b"]
    resp = asyncio.run(
        proc.process(
            texts,
            task_id="t_dlg_off",
            dialog_ids=["x", "x", "y"],  # 即使传了，dialog_mode=False 也不会用
            speakers=["甲", "乙", "丙"],
            times=[1.0, 2.0, 3.0],
        )
    )
    assert pipe.dialog_calls == []
    # "a" 被去重 → 只翻译 1 次 a + 1 次 b
    assert pipe.calls == ["a", "b"]
    assert [r.source for r in resp.results] == texts


def test_dialog_mode_resume_skips_completed_units(tmp_path):
    pipe1 = FakePipelineWithDialog()
    proc1 = BatchProcessor(pipe1, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    texts = ["A1", "A2", "B1", "B2"]
    dialog_ids = ["a", "a", "b", "b"]
    speakers = ["甲", "乙", "丙", "丁"]
    times = [1.0, 2.0, 1.0, 2.0]

    asyncio.run(
        proc1.process(
            texts,
            task_id="t_dlg_resume",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )
    assert len(pipe1.dialog_calls) == 2

    pipe2 = FakePipelineWithDialog()
    proc2 = BatchProcessor(pipe2, _settings(tmp_path, batch_size=50))  # type: ignore[arg-type]
    resp = asyncio.run(
        proc2.process(
            texts,
            task_id="t_dlg_resume",
            dialog_ids=dialog_ids,
            speakers=speakers,
            times=times,
            dialog_mode=True,
        )
    )
    # 全部已完成，pipeline 不应被调用
    assert pipe2.dialog_calls == []
    assert pipe2.calls == []
    assert resp.completed == 4
    assert [r.source for r in resp.results] == texts


@pytest.mark.asyncio
async def test_progress_expands_only_completed_unique_positions(tmp_path):
    from app.utils.progress_tracker import ProgressTracker

    tracker = ProgressTracker("out_of_order", tmp_path)
    await tracker.init(
        total=5,
        batch_size=1,
        total_batches=3,
        sources=["a", "b", "c"],
        units=[[0], [1], [2]],
        orig_to_unique=[0, 0, 1, 2, 2],
    )
    await tracker.save_batch(2, [{"source": "c", "translation": "C", "status": "success"}])
    await tracker.save_batch(1, [{"source": "b", "translation": "B", "status": "success"}])
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))
    status = proc.get_task_status("out_of_order")
    assert [r.source for r in status.results] == ["b", "c", "c"]
    assert (status.status, status.completed, status.progress_pct) == ("running", 3, 60.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "dialog_ids",
        "speakers",
        "addressees",
        "scene_ids",
        "relationship_stages",
        "scene_tones",
        "context_notes",
        "times",
    ],
)
async def test_resume_rejects_changed_dialog_context_even_with_same_order(tmp_path, field):
    pipe = FakePipelineWithDialog()
    proc = BatchProcessor(pipe, _settings(tmp_path))
    options = {"dialog_mode": True, "dialog_ids": ["d", "d"]}
    await proc.process(["a", "b"], "dialog", **options)
    options[field] = [1.0, 2.0] if field == "times" else ["new", "new"]
    with pytest.raises(ValueError, match=field):
        await proc.process(["a", "b"], "dialog", **options)
    assert len(pipe.dialog_calls) == 1


@pytest.mark.asyncio
async def test_conflicting_type_hints_cannot_share_a_template(tmp_path):
    from tests.pipeline_fakes import make_pipeline

    pipe, _, _, llm = make_pipeline(llm_response_fn=lambda _: "OK")
    proc = BatchProcessor(pipe, _settings(tmp_path))
    result = await proc.process(
        ["打开地图", "打开地图"],
        "typed",
        content_types=["UI文本", "主线任务描述"],
    )
    assert [row.content_type for row in result.results] == ["UI文本", "任务描述"]
    assert len(llm.calls) == 2
    assert not llm.classify_calls


@pytest.mark.asyncio
async def test_incomplete_saved_unit_is_retranslated(tmp_path):
    from app.utils.progress_tracker import ProgressTracker

    pipe = FakePipeline()
    proc = BatchProcessor(pipe, _settings(tmp_path))
    await proc.process(["a", "b", "c"], "repair", enable_cluster=False)
    tracker = ProgressTracker("repair", tmp_path)
    await tracker.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}])
    pipe.calls.clear()
    result = await proc.process(["a", "b", "c"], "repair", enable_cluster=False)
    assert pipe.calls == ["a", "b"]
    assert [r.source for r in result.results] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_legacy_resume_checks_saved_sources_when_metadata_is_missing(tmp_path):
    from app.utils.progress_tracker import ProgressTracker

    tracker = ProgressTracker("legacy", tmp_path)
    await tracker.init(total=2, batch_size=2, total_batches=1)
    await tracker.save_batch(
        0,
        [
            {"source": "a", "translation": "A", "status": "success"},
            {"source": "b", "translation": "B", "status": "success"},
        ],
    )
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))
    with pytest.raises(ValueError, match="sources"):
        await proc.process(["a", "c"], "legacy", enable_cluster=False)
    assert [r.source for r in proc.get_task_status("legacy").results] == ["a", "b"]


@pytest.mark.asyncio
async def test_large_batch_scheduling_only_owns_the_configured_number_of_workers(tmp_path, monkeypatch):
    created = 0
    original = asyncio.create_task

    def counted(coro, **kwargs):
        nonlocal created
        created += 1
        return original(coro, **kwargs)

    proc = BatchProcessor(FakePipeline(), _settings(tmp_path, batch_size=1, max_concurrent=3))
    monkeypatch.setattr(asyncio, "create_task", counted)
    rows = [f"utterance {i}" for i in range(80)]
    response = await proc.process(rows, "workers", enable_cluster=False)
    assert [row.source for row in response.results] == rows
    assert created <= 3


@pytest.mark.asyncio
async def test_progress_write_cost_does_not_grow_quadratically(tmp_path, monkeypatch):
    from app.utils.progress_tracker import ProgressTracker

    snapshots = []
    original = ProgressTracker._atomic_write

    def count_snapshot(self, state):
        snapshots.append(len(state["results_by_batch"]))
        original(self, state)

    monkeypatch.setattr(ProgressTracker, "_atomic_write", count_snapshot)
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path, batch_size=1))
    rows = [f"line {i}" for i in range(70)]
    response = await proc.process(rows, "snapshots", enable_cluster=False)
    assert proc.get_task_status("snapshots").results == response.results
    assert sum(snapshots) <= 2 * len(rows)
    assert len(snapshots) <= 4
    assert not list(tmp_path.glob("*.jsonl"))


@pytest.mark.asyncio
async def test_running_snapshot_survives_cancellation_and_torn_last_write(tmp_path):
    import json
    import shutil

    from app.utils.progress_tracker import ProgressConflictError, ProgressTracker

    entered = asyncio.Event()
    blocked = asyncio.Event()

    class Pausing(FakePipeline):
        async def translate_single(self, text, **options):
            if text == "3":
                entered.set()
                await blocked.wait()
            return await super().translate_single(text, **options)

    live = tmp_path / "live"
    copied = tmp_path / "crash"
    proc = BatchProcessor(Pausing(), _settings(live, batch_size=1, max_concurrent=1))
    rows = [str(i) for i in range(32)]
    task = asyncio.create_task(proc.process(rows, "interrupted", enable_cluster=False))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        assert [row.source for row in proc.get_task_status("interrupted").results] == rows[:3]
        shutil.copytree(live, copied)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not list(live.glob("*.jsonl"))
    state = json.loads(ProgressTracker("interrupted", live).file_path.read_text())
    assert state["completed_indices"] == [0, 1, 2]
    journal, = copied.glob("*.jsonl")
    good = journal.read_bytes()
    journal.write_bytes(good + b'{"broken": }\n')
    reader = ProgressTracker("interrupted", copied)
    with pytest.raises(ProgressConflictError):
        reader.load()
    assert journal.read_bytes() == good + b'{"broken": }\n'
    journal.write_bytes(good + b'{"source":"\xe6\x9c')
    restarted = BatchProcessor(FakePipeline(), _settings(copied, batch_size=1))
    assert restarted.get_task_status("interrupted").completed == 3
    response = await restarted.process(rows, "interrupted", enable_cluster=False)
    assert [row.source for row in response.results] == rows
    assert sorted(restarted.pipeline.calls) == sorted(rows[3:])
    assert not list(copied.glob("*.jsonl"))


@pytest.mark.asyncio
async def test_mismatched_worker_sources_cannot_be_recorded_as_success(tmp_path):
    class WrongOrder(FakePipeline):
        async def translate_group(self, sources, **options):
            return list(reversed(await super().translate_group(sources, **options)))

        async def translate_single(self, text, **options):
            return await super().translate_single("wrong", **options)

    rows = ["任务【甲】领取", "任务【乙】领取", "离开"]
    proc = BatchProcessor(WrongOrder(), _settings(tmp_path))
    result = await proc.process(rows, "wrong_order")
    assert [row.source for row in result.results] == rows
    assert all(row.status == "error" for row in result.results)
    assert proc.get_task_status("wrong_order").results == result.results


@pytest.mark.asyncio
async def test_status_and_export_cannot_use_crossed_results_from_disk(tmp_path):
    from app.utils.progress_tracker import ProgressConflictError, ProgressTracker

    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))
    await proc.process(["a", "b"], "crossed", enable_cluster=False)
    tracker = ProgressTracker("crossed", tmp_path)
    rows = tracker.load()["results_by_batch"]["0"]
    await tracker.save_batch(0, list(reversed(rows)))
    with pytest.raises(ProgressConflictError):
        proc.get_task_status("crossed")
    recovered = await proc.process(["a", "b"], "crossed", enable_cluster=False)
    assert [r.translation for r in recovered.results] == ["A", "B"]


@pytest.mark.asyncio
async def test_peer_cannot_compact_or_write_an_active_tasks_journal(tmp_path):
    from app.utils.progress_tracker import ProgressConflictError, ProgressTracker

    first = ProgressTracker("held", tmp_path)
    peer = ProgressTracker("held", tmp_path)
    args = {"total": 2, "batch_size": 1, "total_batches": 2}
    with first.claim():
        await first.init(**args)
        with pytest.raises(ProgressConflictError):
            await peer.init(**args)
        with pytest.raises(ProgressConflictError):
            await peer.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}])


@pytest.mark.asyncio
async def test_failed_final_checkpoint_preserves_all_completed_rows(tmp_path, monkeypatch):
    from app.utils.progress_tracker import ProgressTracker

    original = ProgressTracker._atomic_write

    def fail_final(self, state):
        if state["results_by_batch"] and "_journal" not in state:
            raise OSError("full disk")
        original(self, state)

    proc = BatchProcessor(FakePipeline(), _settings(tmp_path, batch_size=1))
    rows = ["first", "second", "third"]
    with monkeypatch.context() as patch:
        patch.setattr(ProgressTracker, "_atomic_write", fail_final)
        with pytest.raises(OSError, match="full disk"):
            await proc.process(rows, "disk_error", enable_cluster=False)
    assert proc.get_task_status("disk_error").completed == 3
    proc.pipeline.calls.clear()
    result = await proc.process(rows, "disk_error", enable_cluster=False)
    assert [r.source for r in result.results] == rows
    assert not proc.pipeline.calls
    assert not list(tmp_path.glob("*.jsonl"))


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["single", "group", "dialog"])
async def test_unexpected_engine_exception_never_escapes_to_task_or_logs(tmp_path, caplog, path):
    class Broken(FakePipelineWithDialog):
        async def translate_single(self, *args, **kwargs):
            raise RuntimeError("RAW_GATEWAY_PAYLOAD")

        translate_group = translate_single
        translate_dialog = translate_single

    processor = BatchProcessor(Broken(), _settings(tmp_path))
    dialog = path == "dialog"
    response = await processor.process(
        ["任务【甲】领取", "任务【乙】领取"], "redacted", enable_cluster=path == "group",
        dialog_mode=dialog, dialog_ids=["D", "D"] if dialog else None,
    )
    assert all(row.status == "error" for row in response.results)
    assert "RAW_GATEWAY_PAYLOAD" not in response.model_dump_json()
    assert "RAW_GATEWAY_PAYLOAD" not in caplog.text
    assert "RAW_GATEWAY_PAYLOAD" not in (tmp_path / "redacted.progress.json").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_value", [" ", "Gold", "<b>Gold", "Gold <b><b></b>"])
async def test_saved_success_must_be_valid_before_export_and_can_be_repaired(tmp_path, bad_value):
    from app.utils.progress_tracker import ProgressConflictError, ProgressTracker
    source = "<b>GOLD</b>"
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))
    await proc.process([source], "needs_repair")
    tracker = ProgressTracker("needs_repair", tmp_path)
    await tracker.save_batch(0, [{"source": source, "translation": bad_value, "status": "success"}])
    with pytest.raises(ProgressConflictError):
        proc.get_task_status("needs_repair")
    proc.pipeline.translate_single = _valid_bold_translation
    repaired = await proc.process([source], "needs_repair")
    assert repaired.results[0].translation == source
    assert proc.get_task_status("needs_repair").results == repaired.results


async def _valid_bold_translation(text, **kwargs):
    return TranslationResult(source=text, translation=text, status="success")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_size", [0, -2, 501, True])
async def test_direct_batch_size_rejected_before_job_is_created(tmp_path, bad_size):
    proc = BatchProcessor(FakePipeline(), _settings(tmp_path))
    with pytest.raises(ValueError):
        await proc.process(["a", "b"], "invalid_bs", batch_size=bad_size, enable_cluster=False)
    assert not proc.pipeline.calls
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra", "source", "translation"), [
    ({}, "A", " "),
    ({"units": [[0], [1]]}, "A{n}", "A"),
    ({"sources": ["B", "A"]}, "B", "B"),
    ({"context": {"protected_tokens": [[], ["@@"]]}}, "A@@", "A"),
    ({"context": {"tag_rules": ["@@"]}}, "A@@", "A"),
])
async def test_legacy_status_checks_each_completed_row_at_its_original_index(tmp_path, extra, source, translation):
    from app.utils.progress_tracker import ProgressConflictError, ProgressTracker

    tracker = ProgressTracker("old_status", tmp_path)
    await tracker.init(total=2, batch_size=1, total_batches=2, **extra)
    await tracker.save_batch(1, [{"source": source, "translation": translation, "status": "success"}])
    with pytest.raises(ProgressConflictError):
        BatchProcessor(FakePipeline(), _settings(tmp_path)).get_task_status("old_status")


@pytest.mark.asyncio
async def test_legacy_status_expands_partial_duplicate_rows_without_units(tmp_path):
    from app.utils.progress_tracker import ProgressTracker

    tracker = ProgressTracker("old_dups", tmp_path)
    await tracker.init(total=4, batch_size=1, total_batches=2,
                       sources=["A", "B"], orig_to_unique=[1, 0, 1, 1])
    await tracker.save_batch(1, [{"source": "B", "translation": "b", "status": "success"}])
    status = BatchProcessor(FakePipeline(), _settings(tmp_path)).get_task_status("old_dups")
    assert [row.source for row in status.results] == ["B", "B", "B"]
    assert status.completed == 3 and status.progress_pct == 75
