"""End-to-end regressions for translation, progress and glossary provenance.

Only network providers are replaced. All files are local to the test.
"""

import asyncio
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, UploadFile
from fastapi.testclient import TestClient

from app.api.terminology import upload_terminology
from app.api.translate import router
from app.config import Settings
from app.dependencies import get_batch_processor
from app.errors import TranslationError
from app.schemas.rag import RAGSearchResult
from app.services.batch_processor import BatchProcessor
from app.services.project_service import ProjectRegistry, ProjectResourceManager
from app.services.style_guide_service import StyleGuideService
from app.services.terminology_service import TerminologyService
from app.services.translation_pipeline import TranslationPipeline
from app.utils.progress_tracker import ProgressConflictError, ProgressTracker


@pytest.fixture
def engine(tmp_path):
    settings = Settings(progress_dir=str(tmp_path / "progress"), batch_sleep=0, max_concurrent=1)
    manager = ProjectResourceManager(ProjectRegistry(tmp_path / "projects"))
    pid, profile = manager.registry.create(
        name="Regression",
        source_lang="zh",
        target_lang="en",
        target_langs=["en", "ja"],
        qdrant_collection="regression",
    )
    rag = SimpleNamespace(
        collection="test",
        top_k=3,
        search_collections=AsyncMock(return_value=[]),
        find_exact_source_matches_many=AsyncMock(return_value={}),
    )
    llm = SimpleNamespace(translate=AsyncMock(return_value="OK"))
    pipe = TranslationPipeline(
        TerminologyService(),
        rag,
        StyleGuideService(),
        llm,
        project_resources=manager,
    )
    return SimpleNamespace(
        pipe=pipe,
        manager=manager,
        pid=pid,
        folder=profile.profile_dir,
        settings=settings,
        llm=llm.translate,
        batch=BatchProcessor(pipe, settings),
        rag=rag,
    )


def candidates(rows):
    return {row.target for row in rows}


def prompt(engine, index=0):
    return engine.llm.await_args_list[index].args[0][-1]["content"]


@pytest.mark.asyncio
async def test_resume_checks_speakers(engine):
    args = {"dialog_mode": True, "dialog_ids": ["scene", "scene"], "enable_rag": False}
    engine.llm.return_value = "1. Hello\n2. Goodbye"
    await engine.batch.process(["你好", "再见"], "same", speakers=["甲", "乙"], **args)
    with pytest.raises(ValueError, match="speakers"):
        await engine.batch.process(["你好", "再见"], "same", speakers=["乙", "甲"], **args)


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["2. Goodbye\n1. Hello", "1. Hello\n2. Goodbye"])
async def test_dialog_number_and_original_input_order(engine, raw):
    engine.llm.return_value = raw
    result = await engine.batch.process(
        ["再见", "你好"],
        "ordered",
        dialog_mode=True,
        dialog_ids=["d", "d"],
        times=[2, 1],
        speakers=["乙", "甲"],
        enable_rag=False,
    )
    assert [row.translation for row in result.results] == ["Goodbye", "Hello"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["1. A\n1. B", "1. A\n3. B", "2. A\n9. B"])
async def test_dialog_rejects_ambiguous_numbers(engine, raw):
    engine.llm.return_value = raw
    rows = await engine.pipe.translate_dialog(["甲", "乙"], [None, None], enable_rag=False)
    assert [row.status for row in rows] == ["error", "error"]


@pytest.mark.asyncio
async def test_explicit_types_stay_distinct(engine):
    engine.llm.return_value = "OK"
    result = await engine.batch.process(
        ["打开", "打开"],
        "types",
        content_types=["UI文本", "剧情"],
        enable_rag=False,
    )
    assert [row.content_type for row in result.results] == ["UI文本", "剧情"]


@pytest.mark.asyncio
@pytest.mark.parametrize("global_table", [False, True])
async def test_one_glossary_snapshot_per_batch(engine, global_table):
    def change(target):
        entries = [{"source": "月", "target": target}]
        if global_table:
            engine.pipe.terminology_svc.load(entries)
        else:
            engine.manager.replace_terminology(engine.pid, entries)

    def reload_during_translation(_messages):
        change("NewMoon")
        return "OK"

    change("OldMoon")
    engine.llm.side_effect = reload_during_translation
    args = {
        "project_id": None if global_table else engine.pid,
        "enable_rag": False,
        "enable_cluster": False,
        "batch_size": 1,
    }
    await engine.batch.process(["月一", "月二"], "first", **args)
    await engine.batch.process(["月三"], "second", **args)
    assert ["OldMoon" in prompt(engine, i) for i in range(3)] == [True, True, False]
    assert "NewMoon" in prompt(engine, 2)


@pytest.mark.asyncio
async def test_partial_progress_never_duplicates_the_later_row(engine):
    tracker = ProgressTracker("partial", engine.settings.progress_dir)
    await tracker.init(
        total=3,
        batch_size=1,
        total_batches=2,
        sources=["a", "b"],
        units=[[0], [1]],
        orig_to_unique=[0, 0, 1],
    )
    await tracker.save_batch(1, [{"source": "b", "translation": "B", "status": "success"}])
    result = engine.batch.get_task_status("partial")
    assert [row.translation for row in result.results] == ["B"]
    assert result.completed == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ['{"translation":null}', '{"translation":" "}', ""])
async def test_missing_translation_rejected(engine, raw):
    engine.llm.return_value = raw
    assert (await engine.pipe.translate_single("月", enable_rag=False)).status == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "group", "dialog"])
@pytest.mark.parametrize("bad", ["Hi", "{n} <b>Hi</b>", "<b>Hi {n}{n}</b>"])
async def test_protected_token_order_and_count(engine, mode, bad):
    text = "<b>你好 {n}</b>"
    tokens = ["<b>", "{n}", "</b>"]
    if mode == "single":
        engine.llm.return_value = bad
        result = await engine.pipe.translate_single(text, protected_tokens=tokens, enable_rag=False)
    else:
        engine.llm.return_value = f"1. {bad}\n2. Fine"
        kwargs = {"protected_tokens": [tokens, []], "enable_rag": False}
        if mode == "dialog":
            rows = await engine.pipe.translate_dialog([text, "好"], ["甲", "乙"], **kwargs)
        else:
            rows = await engine.pipe.translate_group([text, "好"], **kwargs)
        result = rows[0]
        assert rows[1].status == "success"
    assert result.status == "error"
    assert result.error_msg


@pytest.mark.asyncio
async def test_broken_tm_tokens_cannot_bypass_validation(engine):
    text = "你好 {n}"
    engine.rag.find_exact_source_matches_many.return_value = {
        text: [RAGSearchResult(source=text, target="Hello", score=1)]
    }
    engine.llm.return_value = "Hello {n}"
    row = await engine.pipe.translate_single(
        text,
        protected_tokens=["{n}"],
        use_tm_exact_match=True,
        enable_rag=False,
    )
    assert row.status == "success" and row.translation == "Hello {n}"
    assert not row.tm_exact_match_used


@pytest.mark.asyncio
async def test_resume_retries_failed_single_without_rerunning_success(engine):
    engine.llm.side_effect = ["A", TranslationError("temporary"), "B"]
    args = {"enable_cluster": False, "enable_rag": False, "batch_size": 2}
    first = await engine.batch.process(["甲", "乙", "乙"], "retry", **args)
    assert [r.status for r in first.results] == ["success", "error", "error"]
    second = await engine.batch.process(["甲", "乙", "乙"], "retry", **args)
    assert [r.translation for r in second.results] == ["A", "B", "B"]
    assert engine.llm.await_count == 3


@pytest.mark.asyncio
async def test_dialog_retries_keep_context_and_successful_rows(engine):
    engine.llm.side_effect = ["1. Hello\n2. Lost", "1. Changed\n2. Bye {n}"]
    args = {
        "enable_rag": False,
        "dialog_mode": True,
        "dialog_ids": ["d", "d"],
        "protected_tokens": [[], ["{n}"]],
    }
    await engine.batch.process(["你好", "再见 {n}"], "retry_dialog", **args)
    result = await engine.batch.process(["你好", "再见 {n}"], "retry_dialog", **args)
    assert [r.translation for r in result.results] == ["Hello", "Bye {n}"]
    assert "你好" in prompt(engine, 1) and "再见" in prompt(engine, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("dialog", [False, True])
async def test_term_metadata_is_per_row(engine, dialog):
    engine.pipe.terminology_svc.load([{"source": "月", "target": "Moon"}])
    engine.llm.return_value = "1. Moon\n2. Rain"
    if dialog:
        rows = await engine.pipe.translate_dialog(["月", "雨"], ["甲", "乙"], enable_rag=False)
    else:
        rows = await engine.pipe.translate_group(["月", "雨"], enable_rag=False)
    assert rows[0].terminology_used == [{"source": "月", "target": "Moon"}]
    assert not rows[1].terminology_used


def test_rag_threshold_default(engine):
    assert engine.settings.rag_threshold == 0.85


@pytest.mark.parametrize("file_upload", [False, True])
def test_configured_rag_threshold_and_explicit_zero(engine, file_upload):
    engine.settings.rag_threshold = 0.37
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_batch_processor] = lambda: engine.batch
    with TestClient(app) as client:
        for extra, expected in [({}, 0.37), ({"rag_threshold": 0.0}, 0.0)]:
            if file_upload:
                response = client.post(
                    "/translate/file", files={"file": ("in.txt", b"one")}, data=extra
                )
            else:
                response = client.post("/translate", json={"texts": ["one"], **extra})
            assert response.status_code == 200, response.text
            assert engine.rag.search_collections.await_args.kwargs["threshold"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "group", "dialog"])
async def test_all_variants_reach_model(engine, mode):
    targets = {"Moon", "Luna", "Selene"}
    for target in sorted(targets):
        engine.manager.add_terminology_table(
            engine.pid, target, [{"source": "月", "translations": {"en": target}}]
        )
    args = {"project_id": engine.pid, "enable_rag": False}
    engine.llm.return_value = "1. Moon\n2. Rain"
    if mode == "dialog":
        await engine.pipe.translate_dialog(["月", "雨"], ["甲", "乙"], **args)
    elif mode == "group":
        await engine.pipe.translate_group(["月", "雨"], **args)
    else:
        await engine.pipe.translate_single("月", **args)
    assert all(f'"{value}"' in prompt(engine) for value in targets)


@pytest.mark.asyncio
async def test_candidate_context_stays_next_to_its_translation(engine):
    for target, category, table in [("Sky", "天空", "a"), ("Void", "奖池", "b")]:
        engine.manager.add_terminology_table(
            engine.pid,
            table,
            [
                {
                    "source": "空",
                    "translations": {"en": target},
                    "category": category,
                    "notes": f"{target} usage",
                }
            ],
        )
    await engine.pipe.translate_single("空", project_id=engine.pid, enable_rag=False)
    lines = prompt(engine).splitlines()
    for target, category, table in [("Sky", "天空", "a"), ("Void", "奖池", "b")]:
        assert any(
            f'"{target}"' in line
            and category in line
            and f"[{table}]" in line
            and f"{target} usage" in line
            for line in lines
        )


@pytest.mark.parametrize("named", [False, True])
def test_legacy_terms_and_table_totals_survive_reload(engine, named):
    path = engine.folder / "profile.json"
    config = json.loads(path.read_text())
    if named:
        config["terminology_tables"] = [{"alias": "legacy", "path": "old.json"}]
    else:
        config["terminology"] = "old.json"
    (engine.folder / "old.json").write_text(json.dumps([{"source": "月", "target": "Moon"}]))
    path.write_text(json.dumps(config))
    manager = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
    assert manager.terminology(engine.pid).lookup("月") == "Moon"
    assert manager.terminology(engine.pid, target_lang="ja").lookup("月") is None
    assert manager.terminology_tables(engine.pid)[0]["total"] == 1


def test_alias_case_collision_survives_reload(engine):
    for name, source in [("Base", "月"), ("BASE", "雨")]:
        engine.manager.add_terminology_table(
            engine.pid, name, [{"source": source, "translations": {"en": name}}]
        )
    manager = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
    aliases = [item["alias"].casefold() for item in manager.terminology_tables(engine.pid)]
    assert len(set(aliases)) == 2
    assert manager.terminology(engine.pid).lookup("雨") == "BASE"


@pytest.mark.asyncio
async def test_pair_csv_upload_retains_variants(engine):
    await upload_terminology(
        file=UploadFile(
            file=BytesIO("source,target\n月,Moon\n月,Luna\n".encode()), filename="terms.csv"
        ),
        project_id=engine.pid,
        source_lang="zh",
        target_lang="en",
        svc=TerminologyService(),
        project_resources=engine.manager,
        settings=engine.settings,
    )
    assert candidates(engine.manager.terminology(engine.pid).find_matches("月")) == {"Moon", "Luna"}


@pytest.mark.parametrize("linked", [False, True])
def test_pair_update_never_copies_other_tables(engine, linked):
    manager, pid = engine.manager, engine.pid
    if linked:
        manager.set_linked_terminology(
            pid,
            [
                {"source": "月", "target": "つき", "source_lang": "zh", "target_lang": "ja"},
            ],
        )
    else:
        manager.add_terminology_table(
            pid, "extra", [{"source": "月", "translations": {"ja": "つき"}}]
        )
    manager.replace_terminology(pid, [{"source": "月", "target": "Moon"}], target_lang="en")
    assert manager.terminology(pid, target_lang="ja").lookup("月") == "つき"
    if linked:
        manager.set_linked_terminology(pid, [])
    else:
        manager.remove_terminology_table(pid, "extra")
    assert manager.terminology(pid, target_lang="ja").lookup("月") is None
    assert manager.terminology(pid).lookup("月") == "Moon"


@pytest.mark.asyncio
@pytest.mark.parametrize("times", [None, [101, 103]])
async def test_unverified_dialog_timecodes_rejected(engine, times):
    engine.llm.return_value = "101. Hello\n102. Goodbye"
    rows = await engine.pipe.translate_dialog(
        ["你好", "再见"], ["甲", "乙"], times=times, enable_rag=False
    )
    assert [row.status for row in rows] == ["error", "error"]


@pytest.mark.asyncio
async def test_reordered_dialog_timecodes_match_input(engine):
    engine.llm.return_value = "102. Goodbye\n101. Hello"
    rows = await engine.pipe.translate_dialog(
        ["你好", "再见"], ["甲", "乙"], times=[101, 102], enable_rag=False
    )
    assert [row.translation for row in rows] == ["Hello", "Goodbye"]


@pytest.mark.asyncio
async def test_glossary_change_invalidates_resume(engine):
    args = {"project_id": engine.pid, "enable_rag": False}
    engine.llm.side_effect = ["Moon", TranslationError("temporary"), "Rain"]
    engine.manager.replace_terminology(engine.pid, [{"source": "月", "target": "Moon"}])
    await engine.batch.process(["月", "雨"], "resume_terms", **args)
    engine.manager.add_terminology_table(
        engine.pid, "alt", [{"source": "月", "translations": {"en": "Luna"}}]
    )
    with pytest.raises(ValueError, match="glossary"):
        await engine.batch.process(["月", "雨"], "resume_terms", **args)
    assert engine.llm.await_count == 2


def test_existing_case_collisions_stay_addressable(engine):
    path = engine.folder / "profile.json"
    config = json.loads(path.read_text())
    config["terminology_tables"] = []
    for i, alias in enumerate(["Base", "BASE"]):
        file = engine.folder / f"old{i}.json"
        file.write_text(json.dumps([{"source": "月", "target": alias, "table": alias}]))
        config["terminology_tables"].append({"alias": alias, "path": file.name})
    path.write_text(json.dumps(config))
    manager = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
    rows = manager.terminology(engine.pid).find_matches("月")
    assert {(row.table, row.target) for row in rows} == {("Base", "Base"), ("BASE (2)", "BASE")}
    manager.remove_terminology_table(engine.pid, "BASE (2)")
    assert candidates(manager.terminology(engine.pid).find_matches("月")) == {"Base"}


def test_unambiguous_pair_update_keeps_multilingual_row(engine):
    manager = engine.manager
    manager.replace_multilingual_terminology(
        engine.pid, [{"source": "月", "translations": {"en": "Old", "ja": "つき"}}]
    )
    manager.replace_terminology(engine.pid, [{"source": "月", "target": "Moon"}])
    assert manager.multilingual_terminology(engine.pid) == [
        {"source": "月", "translations": {"en": "Moon", "ja": "つき"}}
    ]


@pytest.mark.asyncio
async def test_mixed_types_in_one_dialog_do_not_share_style(engine):
    engine.llm.return_value = "OK"
    result = await engine.batch.process(
        ["打开", "打开"], "mixed_dialog", dialog_mode=True, dialog_ids=["a", "a"],
        content_types=["UI文本", "剧情"], enable_rag=False,
    )
    assert [row.content_type for row in result.results] == ["UI文本", "剧情"]
    assert all(row.status == "success" for row in result.results)


@pytest.mark.asyncio
async def test_empty_tm_hit_falls_through_to_generation(engine):
    engine.rag.find_exact_source_matches_many.return_value = {
        "月": [RAGSearchResult(source="月", target="  ", score=1)]
    }
    engine.llm.return_value = "Moon"
    row = await engine.pipe.translate_single("月", use_tm_exact_match=True, enable_rag=False)
    assert row.translation == "Moon" and not row.tm_exact_match_used


@pytest.mark.asyncio
async def test_invalid_legacy_success_is_retried(engine):
    args = {"enable_rag": False, "protected_tokens": [["{n}"]]}
    engine.llm.return_value = "Hello {n}"
    await engine.batch.process(["你好 {n}"], "legacy", **args)
    tracker = ProgressTracker("legacy", engine.settings.progress_dir)
    rows = tracker.load()["results_by_batch"]["0"]
    rows[0]["translation"] = "Hello"
    await tracker.save_batch(0, rows)
    result = await engine.batch.process(["你好 {n}"], "legacy", **args)
    assert result.results[0].translation == "Hello {n}"
    assert engine.llm.await_count == 2


@pytest.mark.asyncio
async def test_upload_counts_exclude_untouched_named_tables(engine):
    engine.manager.add_terminology_table(
        engine.pid, "Base", [{"source": "雨", "translations": {"en": "Rain"}}]
    )
    response = await upload_terminology(
        file=UploadFile(
            file=BytesIO("source,target\n月,Moon\n月,Luna\n".encode()), filename="terms.csv"
        ),
        project_id=engine.pid,
        source_lang="zh",
        target_lang="en",
        svc=TerminologyService(),
        project_resources=engine.manager,
        settings=engine.settings,
    )
    assert (response.total, response.added, response.updated) == (3, 2, 0)


@pytest.mark.asyncio
async def test_same_task_cannot_run_twice_while_other_tasks_continue(engine):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def generate(_messages):
        if not entered.is_set():
            entered.set()
            await release.wait()
        return "OK"

    engine.llm.side_effect = generate
    task = asyncio.create_task(engine.batch.process(["甲"], "busy", enable_rag=False))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        other = BatchProcessor(engine.pipe, engine.settings)
        assert other.get_task_status("busy").completed == 0
        assert (await other.process(["乙"], "free", enable_rag=False)).completed == 1
        with pytest.raises(ProgressConflictError):
            await asyncio.wait_for(other.process(["甲"], "busy", enable_rag=False), timeout=2)
    finally:
        release.set()
        await task
    assert (await engine.batch.process(["甲"], "busy", enable_rag=False)).completed == 1
    assert engine.llm.await_count == 2


@pytest.mark.asyncio
async def test_cancelled_task_can_resume(engine):
    entered = asyncio.Event()

    async def block(_messages):
        entered.set()
        await asyncio.Event().wait()

    engine.llm.side_effect = block
    job = asyncio.create_task(engine.batch.process(["甲"], "cancelled", enable_rag=False))
    await asyncio.wait_for(entered.wait(), timeout=2)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    engine.llm.side_effect = None
    result = await engine.batch.process(["甲"], "cancelled", enable_rag=False)
    assert result.results[0].translation == "OK"


@pytest.mark.asyncio
async def test_style_guide_pinned_across_units(engine):
    guide = engine.pipe.style_guide_svc
    guide.load("RULE_OLD")

    def change_guide(_messages):
        guide.load("RULE_NEW")
        return "OK"

    engine.llm.side_effect = change_guide
    await engine.batch.process(
        ["甲", "乙"], "guide", enable_rag=False, enable_cluster=False,
        content_types=["剧情", "剧情"], batch_size=1,
    )
    systems = [call.args[0][0]["content"] for call in engine.llm.await_args_list]
    assert all("RULE_OLD" in system and "RULE_NEW" not in system for system in systems)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["style", "collections", "model", "language_preferences"])
async def test_resume_binds_effective_resources(engine, change):
    args = {"project_id": engine.pid, "content_types": ["剧情"], "enable_rag": True}
    await engine.batch.process(["甲"], "resources", **args)
    if change == "style":
        engine.manager.replace_style_guide(engine.pid, "private style change")
    elif change == "collections":
        engine.manager.registry.update_rag_library_ids(engine.pid, [])
    elif change == "model":
        engine.pipe.llm_svc.model = "replacement"
    else:
        engine.manager.registry.update_language_preferences(engine.pid, {"en": {"locale": "en-GB"}})
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["甲"], "resources", **args)
    assert "private style change" not in ProgressTracker("resources", engine.settings.progress_dir).file_path.read_text()
    assert engine.llm.await_count == 1


def test_inline_context_without_dialog_id_is_not_deduplicated(engine):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_batch_processor] = lambda: engine.batch
    engine.llm.side_effect = ["Mom", "Mother"]
    with TestClient(app) as client:
        response = client.post("/translate", json={
            "texts": ["母亲", "母亲"], "enable_rag": False,
            "speakers": ["Child A", "Child B"], "context_notes": ["casual", "formal"],
        })
    assert response.status_code == 200
    assert [r["translation"] for r in response.json()["results"]] == ["Mom", "Mother"]
    assert "Child A" in prompt(engine) and "casual" in prompt(engine)
    assert "Child B" in prompt(engine, 1) and "formal" in prompt(engine, 1)


@pytest.mark.asyncio
async def test_single_line_dialog_keeps_speaker_without_profile(engine):
    await engine.pipe.translate_dialog(["母亲"], ["Child A"], enable_rag=False)
    assert "Child A" in prompt(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "group", "dialog", "tm"])
async def test_implicit_markers_survive_every_path(engine, mode):
    source = "#Y获得#E {n} 个 %s"
    bad = "Got {n} items"
    if mode == "tm":
        engine.rag.find_exact_source_matches_many.return_value = {
            source: [RAGSearchResult(source=source, target=bad, score=1)]
        }
        engine.llm.return_value = "#YGot#E {n} %s"
        row = await engine.pipe.translate_single(source, enable_rag=False, use_tm_exact_match=True)
        assert row.status == "success" and not row.tm_exact_match_used
        return
    engine.llm.return_value = bad if mode == "single" else f"1. {bad}\n2. Fine"
    if mode == "single":
        row = await engine.pipe.translate_single(source, enable_rag=False)
    elif mode == "group":
        row, _ = await engine.pipe.translate_group([source, "好"], enable_rag=False)
    else:
        row, _ = await engine.pipe.translate_dialog([source, "好"], ["甲", "乙"], enable_rag=False)
    assert row.status == "error"


def test_file_upload_rejects_omitted_variable(engine):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_batch_processor] = lambda: engine.batch
    with TestClient(app) as client:
        response = client.post(
            "/translate/file", files={"file": ("rows.csv", b"source\nHello {player}\n")},
            data={"enable_rag": "false"},
        )
    assert response.status_code == 200
    assert response.json()["results"][0]["status"] == "error"


@pytest.mark.asyncio
async def test_legacy_duplicate_map_is_saved_after_resume(engine):
    tracker = ProgressTracker("legacy_map", engine.settings.progress_dir)
    await tracker.init(total=3, batch_size=1, total_batches=2)
    await tracker.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}])
    processor = BatchProcessor(SimpleNamespace(translate_single=AsyncMock()), engine.settings)
    from app.schemas.translate import TranslationResult

    processor.pipeline.translate_single.return_value = TranslationResult(
        source="b", translation="B", status="success"
    )
    response = await processor.process(["a", "a", "b"], "legacy_map", batch_size=1, enable_cluster=False)
    status = processor.get_task_status("legacy_map")
    assert status.results == response.results and status.completed == 3


@pytest.mark.asyncio
async def test_partial_export_does_not_shift_unfinished_rows(engine):
    from fastapi import HTTPException

    from app.api.translate import export_task_csv

    tracker = ProgressTracker("partial_export", engine.settings.progress_dir)
    await tracker.init(total=2, batch_size=1, total_batches=2, units=[[0], [1]])
    await tracker.save_batch(1, [{"source": "b", "translation": "B", "status": "success"}])
    with pytest.raises(HTTPException) as exc:
        await export_task_csv("partial_export", engine.batch)
    assert exc.value.status_code == 409


@pytest.mark.asyncio
async def test_partial_rag_failure_never_enables_web_search(engine):
    from app.services.rag_service import RAGDiagnostics

    web = SimpleNamespace(enabled=True, search=AsyncMock(return_value=[]))
    engine.pipe.web_search_svc = web
    engine.rag.search_with_diagnostics = AsyncMock(return_value=([], RAGDiagnostics(0.1, 0)))
    engine.rag.search_collections.side_effect = RuntimeError("unavailable")
    engine.llm.return_value = "1. Yes\n2. No"
    rows = await engine.pipe.translate_dialog(["好", "不"], ["甲", "乙"], enable_web_search=True)
    assert all(row.status == "success" and not row.web_search_triggered for row in rows)
    web.search.assert_not_awaited()


@pytest.mark.parametrize("kind", ["named", "legacy", "linked"])
def test_another_worker_sees_glossary_changes_without_mutating_active_batch(engine, kind):
    writer, pid = engine.manager, engine.pid
    reader = ProjectResourceManager(ProjectRegistry(writer.registry.projects_dir))

    def update(target):
        if kind == "named":
            if target:
                writer.add_terminology_table(pid, "base", [{"source": "月", "translations": {"en": target}}])
            else:
                writer.remove_terminology_table(pid, "base")
        elif kind == "legacy":
            writer.replace_terminology(pid, [{"source": "月", "target": target}])
        else:
            writer.set_linked_terminology(pid, [
                {"source": "月", "target": target, "source_lang": "zh", "target_lang": "en"}
            ] if target else [])

    update("Moon")
    pinned = reader.terminology(pid)
    assert pinned.lookup("月") == "Moon"
    assert reader.terminology(pid) is pinned
    replacement = "Luna" if kind == "legacy" else None
    update(replacement)
    assert reader.terminology(pid).lookup("月") == replacement
    assert pinned.lookup("月") == "Moon"


def test_another_worker_sees_localized_style_changes(engine):
    reader = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
    engine.manager.replace_style_guide(engine.pid, "formal", target_lang="ja")
    pinned = reader.style_guide(engine.pid, target_lang="ja")
    engine.manager.replace_style_guide(engine.pid, "casual", target_lang="ja")
    assert reader.style_guide(engine.pid, target_lang="ja").get_rules() == "casual"
    assert pinned.get_rules() == "formal"


def test_another_worker_sees_new_collection_settings(engine):
    reader = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
    assert reader.profile(engine.pid).rag_library_ids is None
    engine.manager.registry.update_rag_library_ids(engine.pid, [])
    assert reader.profile(engine.pid).rag_library_ids == []


def test_concurrent_named_uploads_preserve_both_tables(engine, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from app.services import project_service

    first_ready, second_started, second_done = Event(), Event(), Event()
    persist = project_service._persist_multilingual_project_terminology

    def delay_first(path, entries):
        persist(path, entries)
        if entries[0]["source"] == "月":
            first_ready.set()
            assert second_started.wait(5)
            # Force the stale writer to publish last if the second can overtake it.
            second_done.wait(0.3)

    monkeypatch.setattr(project_service, "_persist_multilingual_project_terminology", delay_first)

    def upload(source, target):
        worker = ProjectResourceManager(ProjectRegistry(engine.manager.registry.projects_dir))
        if source == "日":
            second_started.set()
        worker.add_terminology_table(engine.pid, "Base", [{"source": source, "translations": {"en": target}}])
        if source == "日":
            second_done.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(upload, "月", "Moon")
        assert first_ready.wait(5)
        second = pool.submit(upload, "日", "Sun")
        first.result(timeout=5)
        second.result(timeout=5)

    tables = engine.manager.terminology_tables(engine.pid)
    assert [table["alias"] for table in tables] == ["Base", "Base (2)"]
    terms = engine.manager.terminology(engine.pid)
    assert candidates(terms.find_matches("日月")) == {"Sun", "Moon"}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["dense_threshold", "top_k", "default_web_search_dense_threshold"])
async def test_resume_checks_only_active_retrieval_defaults(engine, field):
    owner = engine.pipe if field.startswith("default_web") else engine.rag
    setattr(owner, field, 3 if field == "top_k" else 0.7)
    kwargs = {"enable_rag": True, "enable_web_search": field.startswith("default_web")}
    explicit = {"rag_threshold": 0, "rag_top_k": 1, "web_search_dense_threshold": 0}
    await engine.batch.process(["甲"], "defaults", **kwargs)
    await engine.batch.process(["甲"], "explicit", **kwargs, **explicit)
    setattr(owner, field, 4 if field == "top_k" else 0.9)
    await engine.batch.process(["甲"], "explicit", **kwargs, **explicit)
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["甲"], "defaults", **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "output", "expected"), [
    ("<b>金币</b>", "</b>Gold<b>", "error"),
    ("<b><i>金币</i></b>", "<b><i>Gold</b></i>", "error"),
    ("<i>金</i><b>币</b>", "<b>Coin</b><i>gold</i>", "success"),
    ("给 %s 加 %d 分", "Add %d points to %s", "error"),
    ("给 %1$s 加 %2$d 分", "Add %2$d points to %1$s", "success"),
])
async def test_implicit_marker_structure(engine, source, output, expected):
    engine.llm.return_value = output
    row = await engine.pipe.translate_single(source, enable_rag=False)
    assert row.status == expected


@pytest.mark.parametrize("kind", ["csv", "json"])
def test_file_translation_preserves_context_even_without_dialog_ids(engine, kind):
    from app.services.project_service import get_project_resource_manager

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_batch_processor] = lambda: engine.batch
    app.dependency_overrides[get_project_resource_manager] = lambda: engine.manager
    engine.llm.side_effect = ["Mom", "Mother"]
    csv = "source,speaker,context_note\n母亲,Child A,friendly\n母亲,Child B,formal"
    rows = [
        {"source": "母亲", "speaker": "Child A", "context_note": "friendly"},
        {"source": "母亲", "speaker": "Child B", "context_note": "formal"},
    ]
    raw = csv.encode() if kind == "csv" else json.dumps(rows).encode()
    with TestClient(app) as client:
        response = client.post(
            "/translate/file", files={"file": (f"rows.{kind}", raw)},
            data={"project_id": engine.pid, "enable_rag": "false"},
        )
    assert response.status_code == 200
    assert [r["translation"] for r in response.json()["results"]] == ["Mom", "Mother"]
    assert "Child A" in prompt(engine) and "friendly" in prompt(engine)
    assert "Child B" in prompt(engine, 1) and "formal" in prompt(engine, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2])
async def test_ordinary_project_forwards_explicit_dialog_notes(engine, count):
    engine.llm.return_value = "Hello" if count == 1 else "1. Hello\n2. Goodbye"
    await engine.pipe.translate_dialog(
        ["你好", "再见"][:count], ["甲", "乙"][:count],
        context_notes=["NOTE_FIRST", "NOTE_LAST"][:count],
        project_id=engine.pid, enable_rag=False,
    )
    assert "NOTE_FIRST" in prompt(engine)
    assert ("NOTE_LAST" in prompt(engine)) == (count == 2)


@pytest.mark.asyncio
async def test_legacy_paired_upload_uses_selected_language_and_rejects_wrong_headers(engine):
    from fastapi import HTTPException

    async def upload(raw):
        return await upload_terminology(
            file=UploadFile(filename="pair.csv", file=BytesIO(raw.encode())),
            settings=engine.settings, svc=engine.pipe.terminology_svc, project_id=engine.pid,
            project_resources=engine.manager, source_lang="zh", target_lang="ja",
        )

    await upload("zh,en,ja\n月,Moon,つき")
    assert engine.manager.terminology(engine.pid, target_lang="ja").lookup("月") == "つき"
    with pytest.raises(HTTPException) as error:
        await upload("zh,en\n月,Moon")
    assert error.value.status_code == 400
    assert engine.manager.terminology(engine.pid, target_lang="ja").lookup("月") == "つき"


@pytest.mark.asyncio
async def test_global_glossary_is_resolved_by_pair_inside_batch(engine):
    for lang, target in [("en", "EnglishOnly"), ("ja", "JapaneseOnly")]:
        await upload_terminology(
            file=UploadFile(filename="pair.csv", file=BytesIO(f"source,target\n月,{target}".encode())),
            settings=engine.settings, svc=engine.pipe.terminology_svc, project_id=None,
            project_resources=engine.manager, source_lang="zh", target_lang=lang,
        )
    for index, lang in enumerate(["en", "ja", "fr"]):
        await engine.batch.process(["月"], lang, source_lang="zh", target_lang=lang, enable_rag=False)
        assert ("EnglishOnly" in prompt(engine, index)) == (lang == "en")
        assert ("JapaneseOnly" in prompt(engine, index)) == (lang == "ja")


@pytest.mark.asyncio
@pytest.mark.parametrize("dialog", [False, True])
async def test_partial_retry_locks_saved_rows_in_context_and_fallback(engine, dialog):
    texts = ["获得月光碎片甲 {n}", "获得月光碎片乙 {n}"]
    options = {"enable_rag": False, "content_types": ["UI文本", "UI文本"]}
    if dialog:
        options.update(dialog_mode=True, dialog_ids=["s", "s"], speakers=["A", "B"])
    engine.llm.return_value = "1. Crystal {n}\n2. Missing marker"
    first = await engine.batch.process(texts, "retry_context", **options)
    assert [row.status for row in first.results] == ["success", "error"]
    engine.llm.return_value = "1. Changed {n}\n2. Crystal shard {n}"
    retried = await engine.batch.process(texts, "retry_context", **options)
    assert [r.translation for r in retried.results] == ["Crystal {n}", "Crystal shard {n}"]
    assert "Crystal {n}" in prompt(engine, 1)
    assert "Missing marker" not in prompt(engine, 1)
    assert not any(r.tm_exact_match_used for r in retried.results)


@pytest.mark.asyncio
async def test_group_fallback_on_retry_skips_successful_rows(engine):
    texts = ["领取日常奖励甲 {n}", "领取日常奖励乙 {n}"]
    engine.llm.side_effect = ["1. Saved {n}\n2. Invalid", "no numbers", "Fixed {n}"]
    for _ in range(2):
        result = await engine.batch.process(texts, "retry_fallback", enable_rag=False)
    assert [r.translation for r in result.results] == ["Saved {n}", "Fixed {n}"]
    assert engine.llm.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "new_value", "scope"), [
    ("llm_temperature", 0.7, "chat"),
    ("llm_base_url", "https://other.invalid/v1", "chat"),
    ("embedding_dimensions", 512, "rag"),
    ("embedding_base_url", "https://other.invalid/v1", "rag"),
    ("qdrant_host", "archive.invalid", "tm"),
    ("qdrant_port", 52227, "tm"),
    ("dense_prefetch", 9, "rag"),
    ("sparse_prefetch", 7, "rag"),
    ("enabled", True, "web"),
    ("max_snippets", 2, "web"),
    ("model", "new-vision", "vision"),
])
async def test_resume_checks_generation_and_retrieval_configuration(engine, field, new_value, scope):
    settings = engine.settings.model_copy(update={
        "llm_base_url": "https://private.invalid", "llm_api_key": "SENSITIVE", "embedding_api_key": "HIDDEN",
    })
    engine.pipe.llm_svc.settings = settings
    engine.rag.settings = settings
    engine.rag.dense_prefetch = engine.rag.sparse_prefetch = 20
    engine.pipe.web_search_svc = SimpleNamespace(enabled=field != "enabled", max_snippets=3)
    engine.pipe.vision_svc = SimpleNamespace(model="old-vision")
    options = {"content_types": ["剧情"], "enable_rag": scope in {"web", "vision", "rag"},
               "enable_web_search": scope in {"web", "vision"}, "enable_vision": scope == "vision",
               "use_tm_exact_match": scope == "tm"}
    engine.rag.search_with_diagnostics = AsyncMock(return_value=([], SimpleNamespace(dense_top1=1.0, sparse_hits=0)))
    await engine.batch.process(["月"], "settings", **options)
    if scope != "chat":
        await engine.batch.process(["月"], "offline", content_types=["剧情"], enable_rag=False)
    owner = {"web": engine.pipe.web_search_svc, "vision": engine.pipe.vision_svc}.get(scope, settings)
    if field.endswith("_prefetch"):
        owner = engine.rag
    setattr(owner, field, new_value)
    if scope != "chat":
        await engine.batch.process(["月"], "offline", content_types=["剧情"], enable_rag=False)
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["月"], "settings", **options)
    state = ProgressTracker("settings", engine.settings.progress_dir).file_path.read_text()
    assert all(secret not in state for secret in ["private.invalid", "SENSITIVE", "HIDDEN"])


@pytest.mark.asyncio
async def test_key_rotation_does_not_invalidate_translation(engine):
    engine.pipe.llm_svc.settings = engine.settings
    args = {"content_types": ["剧情"], "enable_rag": False}
    await engine.batch.process(["月"], "rotate", **args)
    engine.settings.llm_api_key = "new key"
    await engine.batch.process(["月"], "rotate", **args)
    assert engine.llm.await_count == 1


def _managed_library(engine):
    from app.services.rag_service import RAGService
    rag = RAGService(engine.settings, SimpleNamespace(embed_batch=AsyncMock(return_value=[[1.0]])))
    rag._client_loop = asyncio.get_running_loop()
    confirmed = SimpleNamespace(status="completed")
    rag._client_instance = SimpleNamespace(
        upsert=AsyncMock(return_value=confirmed), set_payload=AsyncMock(return_value=confirmed),
        delete_collection=AsyncMock(return_value=True), delete=AsyncMock(return_value=confirmed),
    )
    rag._ensure_collection = AsyncMock()
    rag.search_collections = AsyncMock(return_value=[])
    engine.pipe.rag_svc = rag
    return rag


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["index", "delete", "disable", "remove_file"])
async def test_change_during_translation_never_publishes_mixed_reference_results(engine, operation):
    from app.schemas.rag import CorpusEntry
    rag = _managed_library(engine)

    async def translate(_messages):
        if engine.llm.await_count == 2:
            if operation == "index":
                await rag.index([CorpusEntry(source="月", target="Moon")])
            elif operation == "delete":
                await rag.delete_collection(rag.collection)
            elif operation == "disable":
                await rag.set_knowledge_file_disabled(rag.collection, file_id="x", disabled=True)
            else:
                await rag.delete_knowledge_file_points(rag.collection, file_id="x")
        return "OK"

    engine.llm.side_effect = translate
    args = {"content_types": ["剧情"] * 3, "enable_rag": True, "batch_size": 1, "enable_cluster": False}
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["甲", "乙", "丙"], "changing", **args)
    assert engine.llm.await_count == 2
    assert engine.batch.get_task_status("changing").completed == 1
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["甲", "乙", "丙"], "changing", **args)


@pytest.mark.asyncio
async def test_active_update_only_pauses_translation_using_affected_library(engine):
    from app.schemas.rag import CorpusEntry
    rag = _managed_library(engine)
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow(**kwargs):
        started.set()
        await finish.wait()
        return SimpleNamespace(status="completed")

    rag._client_instance.upsert = slow
    updating = asyncio.create_task(rag.index([CorpusEntry(source="月", target="Moon")]))
    try:
        await asyncio.wait_for(started.wait(), 1)
        args = {"content_types": ["剧情"], "enable_rag": True}
        other = await engine.batch.process(["月"], "other", rag_collection="other", **args)
        assert other.results[0].status == "success"
        with pytest.raises(ProgressConflictError):
            await engine.batch.process(["月"], "updating", **args)
        assert engine.batch.get_task_status("updating") is None
    finally:
        finish.set()
        await updating
    assert (await engine.batch.process(["月"], "updating", **args)).results[0].status == "success"


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["single", "group", "dialog", "fallback", "tm"])
async def test_project_custom_rules_protect_prompts_and_outputs_in_every_path(engine, path):
    engine.manager.registry.update_tag_rules(engine.pid, [r"@@[A-Z]+", r"@@HERO"])
    source = "Captain，请帮助 @@HERO 和 @@HERO"
    invalid = "Captain, please help @@HERO"
    valid = "Captain, please help @@HERO and @@HERO"
    opts = {"project_id": engine.pid, "enable_rag": False}
    if path == "tm":
        engine.rag.find_exact_source_matches_many.return_value = {
            source: [RAGSearchResult(source=source, target=invalid, score=1)]
        }
        engine.llm.return_value = valid
        row = await engine.pipe.translate_single(
            source, protected_tokens=["Captain"], use_tm_exact_match=True, **opts
        )
        assert row.translation == valid and not row.tm_exact_match_used
    else:
        engine.llm.return_value = invalid if path == "single" else f"1. {invalid}\n2. OK"
        if path == "single":
            row = await engine.pipe.translate_single(source, protected_tokens=["Captain"], **opts)
        elif path == "dialog":
            row, second = await engine.pipe.translate_dialog(
                [source, "好"], ["甲", "乙"], protected_tokens=[["Captain"], []], **opts
            )
        else:
            if path == "fallback":
                engine.llm.side_effect = ["invalid group output", invalid, "OK"]
            row, second = await engine.pipe.translate_group([source, "好"], protected_tokens=[["Captain"], []], **opts)
        assert row.status == "error" and "TAG_MISMATCH" in row.translation
        if path != "single":
            assert second.status == "success"
    assert "@@HERO × 2" in prompt(engine)
    assert "Captain" in prompt(engine)


@pytest.mark.asyncio
@pytest.mark.parametrize(("source", "translation", "expected"), [
    ("请按 [BTN_A]", "Press the button", "error"),
    ("请按 [BTN_A]", "Press [BTN_A]", "success"),
    ("#G2奖励#E", "#G3Reward#E", "error"),
    ("开始", "Start [BTN_A]", "error"),
    ("按 %c 继续", "Press to continue", "error"),
    ("获得 {1} 和 {2}", "Receive {2} and {1}", "success"),
])
async def test_project_defaults_are_used_even_without_editor_preprocessing(engine, source, translation, expected):
    engine.llm.return_value = translation
    row = await engine.pipe.translate_single(source, project_id=engine.pid, enable_rag=False)
    assert row.status == expected


@pytest.mark.asyncio
async def test_custom_rules_are_pinned_to_a_batch_and_participate_in_resume(engine):
    engine.manager.registry.update_tag_rules(engine.pid, [r"@@\w+"])

    async def replace_rules(_messages):
        if engine.llm.await_count == 1:
            engine.manager.registry.update_tag_rules(engine.pid, [r"\$\d+"])
        return "Changed"

    engine.llm.side_effect = replace_rules
    args = {"project_id": engine.pid, "batch_size": 1, "enable_cluster": False, "enable_rag": False}
    texts = ["@@FIRST", "@@NEXT"]
    result = await engine.batch.process(texts, "tags", **args)
    assert [row.status for row in result.results] == ["error", "error"]
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(texts, "tags", **args)
    later = await engine.batch.process(texts, "tags2", **args)
    assert [row.status for row in later.results] == ["success", "success"]


@pytest.mark.asyncio
async def test_custom_marker_matching_fails_closed_on_timeout(engine, monkeypatch):
    from app.services import translation_output
    engine.manager.registry.update_tag_rules(engine.pid, [r"@@[A-Z]+"])
    monkeypatch.setattr(translation_output, "_TAG_MATCH_TIMEOUT", 0, raising=False)
    result = await engine.batch.process(
        ["Hello @@HERO"], "timeout", project_id=engine.pid, content_types=["剧情"], enable_rag=False
    )
    assert result.results[0].status == "error"
    engine.llm.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_rag", [True, False])
async def test_reference_corpus_revision_is_independent_of_bilingual_retrieval(engine, enable_rag):
    rag = _managed_library(engine)
    path = engine.folder / "profile.json"
    profile = json.loads(path.read_bytes())
    profile["reference_qdrant_collection"] = "book"
    path.write_text(json.dumps(profile))
    engine.manager.replace_terminology(engine.pid, [{"source": "月", "target": "Moon"}])
    lookup = AsyncMock(return_value=[])
    engine.pipe.reference_corpus_svc = SimpleNamespace(search=lookup, render=lambda *a, **kw: "")
    args = {"project_id": engine.pid, "enable_rag": enable_rag, "use_tm_exact_match": False}
    response = await engine.batch.process(["月"], "book_task", **args)
    assert response.results[0].status == "success"
    lookup.assert_awaited_once()
    with rag.revisions.writing("book"), pytest.raises(ProgressConflictError):
        await engine.batch.process(["月"], "book_busy", **args)
    with pytest.raises(ProgressConflictError):
        await engine.batch.process(["月"], "book_task", **args)


@pytest.mark.asyncio
async def test_status_enforces_pinned_custom_rules_even_after_the_project_changes(engine):
    engine.manager.registry.update_tag_rules(engine.pid, [r"@@\w+"])
    engine.llm.return_value = "Meet @@HERO"
    kwargs = {"project_id": engine.pid, "enable_rag": False}
    translated = await engine.batch.process(["见@@HERO"], "custom_status", **kwargs)
    assert translated.results[0].status == "success"
    engine.manager.registry.update_tag_rules(engine.pid, [r"Meet"])
    assert engine.batch.get_task_status("custom_status").results == translated.results
    tracker = ProgressTracker("custom_status", engine.settings.progress_dir)
    items = tracker.load()["results_by_batch"]["0"]
    await tracker.save_batch(0, [{**items[0], "translation": "No hero"}])
    with pytest.raises(ProgressConflictError):
        engine.batch.get_task_status("custom_status")
    engine.manager.registry.update_tag_rules(engine.pid, [r"@@\w+"])
    fixed = await engine.batch.process(["见@@HERO"], "custom_status", **kwargs)
    assert fixed.results[0].translation == "Meet @@HERO"
    assert engine.llm.await_count == 2


@pytest.mark.parametrize("broken", ["missing", "malformed"])
def test_bad_project_terms_fail_before_submission_with_an_actionable_http_error(engine, broken):
    from app.main import app
    from app.services.project_service import get_project_resource_manager

    engine.manager.add_terminology_table(engine.pid, "file", [{"source": "月", "translations": {"en": "Moon"}}])
    path = engine.manager.profile(engine.pid).terminology_tables[0][1]
    if broken == "missing":
        path.unlink()
    else:
        path.write_text('{"source":')
    saved = app.dependency_overrides.copy()
    app.dependency_overrides[get_project_resource_manager] = lambda: engine.manager
    app.dependency_overrides[get_batch_processor] = lambda: engine.batch
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            res = client.post("/api/v1/translate", json={
                "texts": ["月"], "content_types": ["剧情"], "project_id": engine.pid, "enable_rag": False,
            })
        assert res.status_code == 400
        assert res.json()["error"]["code"] == "project_resource_invalid"
        assert str(path.parent) not in res.text
        engine.llm.assert_not_awaited()
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(saved)


@pytest.mark.asyncio
async def test_implicit_format_order_is_enforced_for_model_and_exact_memory(engine):
    source = "{} 体力 {:.1f}"
    swapped = "Stamina {:.1f} for {}"
    with pytest.raises(ValueError):
        swapped.format("Luna", 32.5)
    engine.llm.return_value = swapped
    row = await engine.pipe.translate_single(source, enable_rag=False)
    assert row.status == "error"
    engine.rag.find_exact_source_matches_many.return_value = {
        source: [RAGSearchResult(source=source, target=swapped, score=1)]
    }
    engine.llm.return_value = "{} has {:.1f} stamina"
    repaired = await engine.pipe.translate_single(source, enable_rag=False, use_tm_exact_match=True)
    assert repaired.status == "success" and not repaired.tm_exact_match_used
    assert repaired.translation.format("Luna", 32.5) == "Luna has 32.5 stamina"


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
async def test_project_default_rules_distinguish_discount_text_and_octal_format(engine, legacy):
    from app.services.translation_output import required_markers

    if legacy:
        path = engine.folder / "profile.json"
        data = json.loads(path.read_text())
        data["tag_rules"][1:3] = [r"\{[^{}]*\}", r"%(?:\d+\$)?[a-zA-Z]"]
        path.write_text(json.dumps(data))
    source = "限时 50%off"
    engine.llm.return_value = "50% de réduction"
    result = await engine.pipe.translate_single(source, project_id=engine.pid, enable_rag=False)
    assert result.status == "success"
    rules = engine.manager.profile(engine.pid).tag_rules
    assert not required_markers(source, rules)
    assert required_markers("数值 %o", rules)["%o"] == 1
    assert "50%" in result.translation

    engine.manager.registry.update_tag_rules(engine.pid, [r"%[a-zA-Z]"])
    strict = await engine.pipe.translate_single(source, project_id=engine.pid, enable_rag=False)
    assert strict.status == "error"
