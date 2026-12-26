"""ProgressTracker 单元测试。"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.utils.progress_tracker import ProgressTracker


@pytest.fixture
def tmp_progress(tmp_path, monkeypatch):
    # 每用例独立 task_id，避免 _locks 类变量串扰
    return tmp_path


def test_load_returns_empty_when_missing(tmp_progress):
    tr = ProgressTracker("never_existed_xyz", tmp_progress)
    state = tr.load()
    assert state["total"] == 0
    assert state["completed_indices"] == []
    assert state["results_by_batch"] == {}


def test_init_creates_file(tmp_progress):
    tr = ProgressTracker("task_init", tmp_progress)
    state = asyncio.run(tr.init(total=10, batch_size=5, total_batches=2))
    assert tr.file_path.exists()
    assert state["total"] == 10
    assert state["batch_size"] == 5
    assert state["total_batches"] == 2


def test_save_batch_and_collect(tmp_progress):
    tr = ProgressTracker("task_save", tmp_progress)
    asyncio.run(tr.init(total=4, batch_size=2, total_batches=2))
    asyncio.run(
        tr.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}])
    )
    asyncio.run(
        tr.save_batch(
            1,
            [
                {"source": "b", "translation": "B", "status": "success"},
                {"source": "c", "translation": "C", "status": "success"},
            ],
        )
    )
    results = tr.collect_results()
    assert [r["source"] for r in results] == ["a", "b", "c"]


def test_save_batch_out_of_order_collects_in_order(tmp_progress):
    tr = ProgressTracker("task_oo", tmp_progress)
    asyncio.run(tr.init(total=4, batch_size=2, total_batches=2))
    # 故意先保存 batch 1 再 batch 0，确认 collect 按 index 排序
    asyncio.run(tr.save_batch(1, [{"source": "b", "translation": "B", "status": "success"}]))
    asyncio.run(tr.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}]))
    results = tr.collect_results()
    assert [r["source"] for r in results] == ["a", "b"]


def test_init_preserves_existing_state(tmp_progress):
    tr = ProgressTracker("task_resume", tmp_progress)
    asyncio.run(tr.init(total=4, batch_size=2, total_batches=2))
    asyncio.run(
        tr.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}])
    )
    # 二次 init 不应清空
    state = asyncio.run(tr.init(total=4, batch_size=2, total_batches=2))
    assert state["completed_indices"] == [0]


def test_init_treats_missing_tm_exact_flag_as_legacy_false(tmp_progress):
    tr = ProgressTracker("task_legacy_tm_context", tmp_progress)
    legacy_context = {"project_id": "wwm/zh-en", "enable_rag": True}
    asyncio.run(
        tr.init(
            total=1,
            batch_size=1,
            total_batches=1,
            sources=["source"],
            content_types=[None],
            units=[[0]],
            orig_to_unique=[0],
            context=legacy_context,
        )
    )

    state = asyncio.run(
        tr.init(
            total=1,
            batch_size=1,
            total_batches=1,
            sources=["source"],
            content_types=[None],
            units=[[0]],
            orig_to_unique=[0],
            context={**legacy_context, "use_tm_exact_match": False},
        )
    )

    assert state["context"] == legacy_context


def test_init_rejects_enabling_tm_exact_for_legacy_progress(tmp_progress):
    tr = ProgressTracker("task_legacy_tm_context_true", tmp_progress)
    legacy_context = {"project_id": "wwm/zh-en", "enable_rag": True}
    asyncio.run(
        tr.init(
            total=1,
            batch_size=1,
            total_batches=1,
            sources=["source"],
            content_types=[None],
            units=[[0]],
            orig_to_unique=[0],
            context=legacy_context,
        )
    )

    with pytest.raises(ValueError, match="context.use_tm_exact_match"):
        asyncio.run(
            tr.init(
                total=1,
                batch_size=1,
                total_batches=1,
                sources=["source"],
                content_types=[None],
                units=[[0]],
                orig_to_unique=[0],
                context={**legacy_context, "use_tm_exact_match": True},
            )
        )


@pytest.mark.parametrize("legacy_context_state", ["empty", "missing"])
def test_init_rejects_enabling_tm_exact_when_legacy_context_is_empty(
    tmp_progress, legacy_context_state
):
    tr = ProgressTracker(f"task_legacy_empty_context_{legacy_context_state}", tmp_progress)
    init_args = {
        "total": 1,
        "batch_size": 1,
        "total_batches": 1,
        "sources": ["source"],
        "content_types": [None],
        "units": [[0]],
        "orig_to_unique": [0],
    }
    asyncio.run(tr.init(**init_args, context={}))
    if legacy_context_state == "missing":
        legacy_state = json.loads(tr.file_path.read_text(encoding="utf-8"))
        legacy_state.pop("context")
        tr.file_path.write_text(json.dumps(legacy_state), encoding="utf-8")

    with pytest.raises(ValueError, match="context.use_tm_exact_match"):
        asyncio.run(
            tr.init(
                **init_args,
                context={"project_id": "wwm/zh-en", "use_tm_exact_match": True},
            )
        )


def test_atomic_write_no_tmp_leftover(tmp_progress):
    tr = ProgressTracker("task_atomic", tmp_progress)
    asyncio.run(tr.init(total=2, batch_size=1, total_batches=2))
    asyncio.run(tr.save_batch(0, [{"source": "a", "translation": "A", "status": "success"}]))
    leftover = list(tmp_progress.glob("*.tmp"))
    assert leftover == []
    # 文件可被重新解析
    raw = json.loads(tr.file_path.read_text(encoding="utf-8"))
    assert raw["task_id"] == "task_atomic"


@pytest.mark.asyncio
@pytest.mark.parametrize(("field", "malformed"), [
    ("total", "2"), ("total_batches", True), ("batch_size", -1),
    ("completed_indices", [0, 0]), ("completed_indices", ["1"]),
    ("completed_indices", [5]), ("completed_indices", [False]),
    ("units", [[0], [0]]), ("units", [[], [1]]), ("units", [[0], ["1"]]),
    ("orig_to_unique", [0, 3]), ("orig_to_unique", [0]), ("orig_to_unique", [1, 1]),
    ("context", ["wrong"]), ("context", {"protected_tokens": 4}),
    ("sources", [4, "b"]), ("content_types", [None]),
    ("results_by_batch", {"wrong": []}), ("results_by_batch", {"0": [None]}),
    ("results_by_batch", {"0": [7]}), ("results_by_batch", {"0": "row"}),
    ("results_by_batch", {"0": [{"source": 1, "status": "success", "translation": "A"}]}),
    ("results_by_batch", {"0": [{"source": "a", "status": "success", "translation": "A", "rag_references": 2}]}),
])
async def test_invalid_nested_progress_stays_untouched(tmp_path, field, malformed):
    from app.utils.progress_tracker import ProgressConflictError

    tracker = ProgressTracker("structural", tmp_path)
    args = {
        "total": 2, "batch_size": 1, "total_batches": 2, "sources": ["a", "b"],
        "units": [[0], [1]], "orig_to_unique": [0, 1],
    }
    state = await tracker.init(**args)
    state[field] = malformed
    before = json.dumps(state)
    tracker.file_path.write_text(before)
    with pytest.raises(ProgressConflictError):
        tracker.load()
    with pytest.raises(ProgressConflictError):
        await tracker.init(**args)
    assert tracker.file_path.read_text() == before


@pytest.mark.parametrize("data", [
    '"translation":"A","translation":"B","status":"success"',
    '"translation":"A","status":"unknown"',
    '"translation":"A","status":"success","tm_exact_match_score":NaN',
    '"translation":"A","status":"success","rag_references":[{"score":1e350}]',
    r'"translation":"\udabc","status":"success"',
    r'"translation":"a\u0000b","status":"success"',
])
def test_invalid_progress_values_cannot_be_returned_or_exported(tmp_path, data):
    from app.utils.progress_tracker import ProgressConflictError
    tracker = ProgressTracker("invalid_value", tmp_path)
    tracker.file_path.write_text(
        '{"total":1,"batch_size":1,"total_batches":1,"completed_indices":[0],'
        '"results_by_batch":{"0":[{"source":"a",' + data + '}]}}'
    )
    with pytest.raises(ProgressConflictError):
        tracker.load()


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [True, -1, 1, 2.0])
async def test_invalid_batch_write_keeps_last_good_snapshot(tmp_path, index):
    from app.utils.progress_tracker import ProgressConflictError
    tracker = ProgressTracker("snapshot", tmp_path)
    await tracker.init(total=1, batch_size=1, total_batches=1)
    before = tracker.file_path.read_bytes()
    with pytest.raises((ValueError, ProgressConflictError)):
        await tracker.save_batch(index, [{"source": "a", "translation": "A", "status": "success"}])
    assert tracker.file_path.read_bytes() == before


@pytest.mark.asyncio
async def test_a_complete_repeated_journal_record_is_rejected(tmp_path):
    from app.utils.progress_tracker import ProgressConflictError
    tracker = ProgressTracker("duplicate_records", tmp_path)
    state = await tracker.init(total=1, batch_size=1, total_batches=1)
    with tracker.claim(), tracker.record_batches(state) as append:
        append(0, [{"source": "a", "translation": "A", "status": "success"}])
        journal, = tmp_path.glob("*.progress.jsonl")
        journal.write_bytes(journal.read_bytes() * 2)
        with pytest.raises(ProgressConflictError):
            tracker.load()


@pytest.mark.asyncio
@pytest.mark.parametrize("rules", ["bad", [1], [""], ["x" * 501], ["a"] * 21, ["("], ["a*"]])
async def test_unusable_saved_rules_do_not_bypass_marker_validation(tmp_progress, rules):
    from app.utils.progress_tracker import ProgressConflictError

    tracker = ProgressTracker("bad_rules", tmp_progress)
    state = await tracker.init(total=1, total_batches=1, batch_size=1)
    state["context"] = {"tag_rules": rules}
    tracker.file_path.write_text(json.dumps(state))
    with pytest.raises(ProgressConflictError):
        tracker.load()
