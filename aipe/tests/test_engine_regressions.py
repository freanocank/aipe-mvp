"""End-to-end regressions for translation, progress and glossary provenance.

Only network providers are replaced. All files are local to the test.
"""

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
from app.utils.progress_tracker import ProgressTracker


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
