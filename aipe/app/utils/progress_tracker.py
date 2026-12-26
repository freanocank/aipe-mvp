"""断点续传：批量翻译的进度文件读写。

文件格式（``data/progress/{task_id}.progress.json``）:
```
{
  "task_id": "...",
  "total": 1234,
  "batch_size": 50,
  "total_batches": 25,
  "completed_indices": [0, 1, 2, ...],
  "results_by_batch": {"0": [TranslationResult, ...], "1": [...]},
  "last_updated": "2026-05-09T12:00:00Z"
}
```

设计要点：
- 初始和结束快照通过临时文件原子替换。执行中的各批次追加到独立日志，读取时合并。
- ``results_by_batch`` 用字符串 key（JSON 兼容），加载时不重组顺序，由调用方按 0..N 拼回
- 同一个 ``task_id`` 在进程内通过 ``asyncio.Lock`` 串行化写入，避免并发写交错
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, ClassVar
from weakref import WeakValueDictionary

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from app.schemas.translate import TranslationResult
from app.utils.text_utils import parse_tag_rules, read_strict_json

MAX_TASK_ID_BYTES = 255 - len(".progress.json.tmp")


class ProgressConflictError(ValueError):
    """同名任务已存在，但输入或翻译上下文与本次请求不符。"""


class CorpusRevisions:
    """Local generation tokens for Qdrant writes made through this engine.

    Use the same persistent volume as task progress. Reading never creates a file
    or contacts Qdrant. Writers change the token before submitting any points,
    so even an interrupted or partially applied update invalidates old results.
    """

    _owner: ClassVar[ContextVar[tuple[Path, BinaryIO, str] | None]] = ContextVar("corpus_writer", default=None)

    def __init__(self, progress_dir: str | Path | None):
        self.root = Path(progress_dir) / ".rag" if progress_dir else None

    def _path(self, collection: str) -> Path:
        assert self.root is not None
        return self.root / f"{uuid.uuid5(uuid.NAMESPACE_URL, collection)}.version"

    @contextmanager
    def writing(self, collection: str, *, expected: str | None = None) -> Iterator[str | None]:
        if self.root is None:
            yield None
            return
        path = self._path(collection)
        # One CLI import can spawn multiple indexing tasks. Only descendants of
        # its context inherit ownership, and only while the handle is open.
        parent = self._owner.get()
        if parent and parent[0] == path and not parent[1].closed:
            yield parent[2]
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ProgressConflictError("该语料库正在更新，请稍后重试") from exc
            if expected is not None:
                handle.seek(0)
                if handle.read(17).hex() != expected:
                    raise ProgressConflictError("目标库已更改，不能复用 --progress")
            revision = uuid.uuid4()
            handle.truncate(0)
            handle.write(revision.bytes)
            handle.flush()
            owner = self._owner.set((path, handle, revision.hex))
            try:
                yield revision.hex
            finally:
                self._owner.reset(owner)

    def current(self, collection: str) -> str | None:
        """Return the generation of this import or the last global writer."""
        owner = self._owner.get()
        if self.root is not None and owner and owner[0] == self._path(collection) and not owner[1].closed:
            return owner[2]
        return self.snapshot((collection,)).get(collection)

    def snapshot(self, collections: tuple[str, ...]) -> dict[str, str]:
        result: dict[str, str] = {}
        if self.root is None:
            return result
        for collection in collections:
            try:
                with self._path(collection).open("rb") as handle:
                    fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    token = handle.read(17)
            except FileNotFoundError:
                continue
            except BlockingIOError as exc:
                raise ProgressConflictError("所选语料库正在更新，请稍后重试") from exc
            except OSError as exc:
                raise ProgressConflictError("无法读取语料库版本，请检查进度目录") from exc
            if len(token) != 16:
                raise ProgressConflictError("语料库版本记录不完整，请检查进度目录")
            result[collection] = token.hex()
        return result


class _SavedProgress(BaseModel):
    """校验持久化结构，保留老进度缺失的可选映射，不接受隐式类型转换。"""

    model_config = ConfigDict(strict=True)
    total: NonNegativeInt
    batch_size: NonNegativeInt
    total_batches: NonNegativeInt
    completed_indices: list[NonNegativeInt]
    results_by_batch: dict[str, list[TranslationResult]]
    sources: list[str]
    content_types: list[str | None]
    units: list[list[NonNegativeInt]]
    orig_to_unique: list[NonNegativeInt]
    context: dict[str, Any]

    def check_mapping(self) -> None:
        completed = set(self.completed_indices)
        if len(completed) != len(self.completed_indices) or any(i >= self.total_batches for i in completed):
            raise ValueError("completed_indices")
        for key, rows in self.results_by_batch.items():
            if any(row.status not in {"success", "error"} for row in rows):
                raise ValueError("status")
            if not key.isdecimal() or str(int(key)) != key or int(key) >= self.total_batches:
                raise ValueError("results_by_batch")

        unique = self.total
        if self.orig_to_unique:
            unique = len(set(self.orig_to_unique))
            if len(self.orig_to_unique) != self.total or max(self.orig_to_unique) >= unique:
                raise ValueError("orig_to_unique")
        if self.units:
            indices = [i for unit in self.units for i in unit]
            if (len(self.units) != self.total_batches or not all(self.units)
                    or len(indices) != unique or len(set(indices)) != unique or max(indices) >= unique):
                raise ValueError("units")
        if sum(map(len, self.results_by_batch.values())) > unique:
            raise ValueError("results_by_batch")
        if self.sources and len(self.sources) != unique:
            raise ValueError("sources")
        if self.content_types and len(self.content_types) != unique:
            raise ValueError("content_types")
        if "tag_rules" in self.context:
            parse_tag_rules(self.context["tag_rules"])
        protected = self.context.get("protected_tokens")
        if protected is not None and (
            not isinstance(protected, list)
            or (protected and len(protected) != unique)
            or any(not isinstance(row, list) or not all(isinstance(t, str) for t in row) for row in protected)
        ):
            raise ValueError("protected_tokens")


def validate_task_id(task_id: str) -> str:
    """A task must be addressable as both a single URL segment and a local file."""
    if (
        not task_id.strip() or task_id in {".", ".."} or not task_id.isprintable()
        or "/" in task_id or "\\" in task_id
        or len(task_id.encode("utf-8")) > MAX_TASK_ID_BYTES
    ):
        raise ValueError("task_id 不能为空、包含路径分隔符或控制字符，也不能超过文件名长度上限")
    return task_id


class ProgressTracker:
    """单个 task 的进度文件读写。线程内单实例，进程内同名 task 共享 ``asyncio.Lock``。"""

    _locks: ClassVar[WeakValueDictionary[Path, asyncio.Lock]] = WeakValueDictionary()

    def __init__(self, task_id: str, progress_dir: str | Path):
        self.task_id = validate_task_id(task_id)
        self.progress_dir = Path(progress_dir)
        self.file_path = self.progress_dir / f"{task_id}.progress.json"
        self._lock = self._locks.setdefault(self.file_path, asyncio.Lock())
        self._owner: asyncio.Task | None = None

    @contextmanager
    def claim(self) -> Iterator[None]:
        """同目录下只允许一个执行者，跨进程生效，查询不受阻塞。"""
        try:
            caller = asyncio.current_task()
        except RuntimeError:  # 允许同步调用方持有文件锁。
            caller = None
        if caller is not None and caller is self._owner:
            yield
            return
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        # The progress JSON is replaced on each save. Lock a stable sibling inode.
        with self.file_path.with_suffix(".lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ProgressConflictError("该任务正在执行，请查询任务进度") from exc
            self._owner = caller
            try:
                yield
            finally:
                self._owner = None

    # ---------- IO ----------

    def load(self) -> dict[str, Any]:
        """查询不加写锁。读快照与打开日志之间若已完成合并，重新读取新快照。"""
        for _ in range(3):
            try:
                try:
                    data = read_strict_json(self.file_path.read_bytes())
                except FileNotFoundError:
                    return self._empty_state()
                if not isinstance(data, dict) or data.get("task_id", self.task_id) != self.task_id:
                    raise ValueError("task_id")
                state = {**self._empty_state(), **data}
                if "_journal" in state:
                    try:
                        self._replay(state)
                    except FileNotFoundError:
                        continue
                _SavedProgress.model_validate(state).check_mapping()
                return state
            except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
                raise ProgressConflictError("任务进度无法读取或格式不正确，已保留原文件") from exc
        raise ProgressConflictError("任务增量进度缺失，请检查原文件或更换 task_id")

    def _journal_path(self, generation: str) -> Path:
        # 路径由本任务及代次共同确定。读者不会把上一次执行的迟到记录合进新任务。
        if not isinstance(generation, str) or uuid.UUID(hex=generation).hex != generation:
            raise ValueError("journal")
        name = uuid.uuid5(uuid.NAMESPACE_URL, f"{self.task_id}:{generation}")
        return self.progress_dir / f".{name}.progress.jsonl"

    def _replay(self, state: dict[str, Any]) -> None:
        completed = set(state["completed_indices"])
        replayed: set[int] = set()
        with self._journal_path(state["_journal"]).open("rb") as stream:
            for line in stream:
                # 末尾换行是提交标记。读到写入中的半行时，保留此前所有完整记录。
                if not line.endswith(b"\n"):
                    break
                idx, rows, updated = read_strict_json(line)
                if type(idx) is not int or idx < 0 or not isinstance(rows, list) or not isinstance(updated, str):
                    raise ValueError("journal row")
                if idx in replayed:
                    raise ValueError("duplicate journal record")
                replayed.add(idx)
                state["results_by_batch"][str(idx)] = rows
                state["last_updated"] = updated
                completed.add(idx)
        state["completed_indices"] = sorted(completed)

    def _checkpoint(self, state: dict[str, Any]) -> None:
        generation = state.pop("_journal", None)
        self._atomic_write(state)
        if generation is not None:
            self._journal_path(generation).unlink(missing_ok=True)

    @contextmanager
    def record_batches(
        self, state: dict[str, Any]
    ) -> Iterator[Callable[[int, list[dict]], None]]:
        """在 claim 持有期内逐单元落盘。工作协程只在同步追加期间共享写句柄。"""
        generation = uuid.uuid4().hex
        path = self._journal_path(generation)
        completed = set(state["completed_indices"])
        with path.open("xb") as stream:
            try:
                self._atomic_write({**state, "_journal": generation})
            except OSError:
                path.unlink(missing_ok=True)
                raise

            def record(index: int, results: list[dict]) -> None:
                now = _now_iso()
                line = json.dumps([index, results, now], ensure_ascii=False, allow_nan=False)
                stream.write((line + "\n").encode())
                stream.flush()
                state["results_by_batch"][str(index)] = results
                state["last_updated"] = now
                completed.add(index)

            try:
                yield record
            finally:
                # 取消与异常同样合并已落盘的结果。若替换失败，原快照和日志仍可恢复。
                state["completed_indices"] = sorted(completed)
                state["_journal"] = generation
                self._checkpoint(state)

    async def init(
        self,
        *,
        total: int,
        batch_size: int,
        total_batches: int,
        sources: list[str] | None = None,
        content_types: list[str | None] | None = None,
        units: list[list[int]] | None = None,
        orig_to_unique: list[int] | None = None,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """初始化进度文件。已存在则按现状返回，便于断点续传。

        ``units`` 是每个 batch_index 对应的"原始输入索引列表"，用于查询时把结果
        按原始顺序还原（聚类后 batch 顺序 ≠ 原始顺序）。

        ``orig_to_unique`` 是"原始索引 → unique 索引"的映射，用于去重后的 fan-out。
        """
        requested = {
            "total": total,
            "batch_size": batch_size,
            "total_batches": total_batches,
            "sources": sources or [],
            "content_types": content_types or [],
            "units": units or [],
            "orig_to_unique": orig_to_unique or [],
            "context": _normalize_context(context),
        }
        async with self._lock:
            with self.claim():
                return self._initialize(requested)

    def _initialize(self, requested: dict[str, Any]) -> dict[str, Any]:
        if self.file_path.exists():
            state = self.load()
            mismatches = _state_mismatches(state, requested)
            if mismatches:
                joined = ", ".join(mismatches)
                raise ProgressConflictError(
                    f"断点续传任务 {self.task_id} 的输入/上下文不一致（{joined}），"
                    "请使用新的 task_id"
                )
            # Older progress files lack the unit map. GET and CSV need the same
            # validated mapping as the resumed POST, including duplicate inputs.
            missing = {k: v for k, v in requested.items() if v and not state.get(k)}
            if missing or "_journal" in state:
                state.update(missing)
                self._checkpoint(state)
            return state

        state = self._empty_state()
        now = _now_iso()
        state.update(requested, task_id=self.task_id, created_at=now, last_updated=now)
        self.progress_dir.mkdir(parents=True, exist_ok=True)
        self._atomic_write(state)
        return state

    async def save_batch(self, batch_index: int, results: list[dict]) -> dict[str, Any]:
        """把单个 batch 的结果落盘。``results`` 已是 dict 形式（TranslationResult.model_dump()）。"""
        async with self._lock:
            with self.claim():
                state = self.load()
                if type(batch_index) is not int or not 0 <= batch_index < state["total_batches"]:
                    raise ProgressConflictError("任务进度批次编号无效")
                results_by_batch = state.setdefault("results_by_batch", {})
                completed = set(state.setdefault("completed_indices", []))

                results_by_batch[str(batch_index)] = results
                completed.add(batch_index)
                state["completed_indices"] = sorted(completed)
                state["last_updated"] = _now_iso()
                _SavedProgress.model_validate(state).check_mapping()
                self._checkpoint(state)
                return state

    def collect_results(self, state: dict[str, Any] | None = None) -> list[dict]:
        """按 batch_index 顺序展平所有结果。已完成 batch 的结果按顺序拼接。"""
        st = state if state is not None else self.load()
        rb = st.get("results_by_batch") or {}
        out: list[dict] = []
        for i in sorted(int(k) for k in rb):
            out.extend(rb[str(i)])
        return out

    # ---------- helpers ----------

    def _atomic_write(self, state: dict[str, Any]) -> None:
        tmp = self.file_path.with_suffix(self.file_path.suffix + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.file_path)

    def _empty_state(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "total": 0,
            "batch_size": 0,
            "total_batches": 0,
            "completed_indices": [],
            "results_by_batch": {},
            "sources": [],
            "content_types": [],
            "units": [],
            "orig_to_unique": [],
            "context": {},
            "created_at": None,
            "last_updated": None,
        }


def _normalize_context(context: dict[str, Any] | None) -> dict[str, Any]:
    if not context:
        return {}
    return {k: v for k, v in context.items() if v is not None}


def _state_mismatches(state: dict[str, Any], requested: dict[str, Any]) -> list[str]:
    mismatches: list[str] = []
    if state.get("total") != requested["total"]:
        mismatches.append("total")

    for key in (
        "batch_size",
        "total_batches",
        "sources",
        "content_types",
        "units",
        "orig_to_unique",
    ):
        existing = state.get(key)
        if existing and existing != requested[key]:
            mismatches.append(key)

    # 旧文件没有 sources 时，至少核对已完成行，防止同长度的另一批输入复用旧译文。
    if not state.get("sources") and requested["sources"]:
        saved = state.get("results_by_batch") or {}
        for i, indices in enumerate(requested["units"]):
            rows = saved.get(str(i)) or []
            if len(rows) != len(indices):
                continue
            if any(
                row.get("source", "").strip() != requested["sources"][index].strip()
                for row, index in zip(rows, indices, strict=True)
            ):
                mismatches.append("sources")
                break

    existing_context_raw = state.get("context") or {}
    requested_context_raw = requested.get("context") or {}
    if existing_context_raw or requested_context_raw:
        if not existing_context_raw and requested_context_raw:
            legacy_context = _context_with_compat_defaults(existing_context_raw)
            requested_context = _context_with_compat_defaults(requested_context_raw)
            legacy_keys = (
                "project_id",
                "rag_collection",
                "use_tm_exact_match",
                "source_lang",
                "target_lang",
                "protected_tokens",
                "dialog_mode",
                "glossary_digest",
                "resource_digest",
            )
            mismatches.extend(
                f"context.{key}" for key in legacy_keys if legacy_context[key] != requested_context[key]
            )
            return mismatches
        existing_context = _context_with_compat_defaults(existing_context_raw)
        requested_context = _context_with_compat_defaults(requested_context_raw)
        if existing_context != requested_context:
            changed = sorted(set(existing_context) | set(requested_context))
            mismatches.extend(
                f"context.{key}"
                for key in changed
                if existing_context.get(key) != requested_context.get(key)
            )
    return mismatches


def _context_with_compat_defaults(context: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(context)
    normalized.setdefault("project_id", None)
    normalized.setdefault("rag_collection", None)
    normalized.setdefault("glossary_digest", None)
    normalized.setdefault("resource_digest", None)
    normalized.setdefault("dialog_mode", False)
    normalized.setdefault("use_tm_exact_match", False)
    if not any(normalized.get("protected_tokens") or []):
        normalized["protected_tokens"] = []
    normalized.setdefault("source_lang", "zh")
    normalized.setdefault("target_lang", "en")
    return normalized


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


__all__ = ["MAX_TASK_ID_BYTES", "CorpusRevisions", "ProgressConflictError", "ProgressTracker", "validate_task_id"]
