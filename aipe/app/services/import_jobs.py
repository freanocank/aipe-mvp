"""语料入库任务（import job）的持久化与进度计算。

语料入库是长耗时操作（实测约 134 行/秒：20 万行约 25 分钟）。同步请求会让浏览器
干等，超时后用户也无法判断到底成功没有。这里把每次入库落成一个小 JSON 文件：

- 存放位置复用已有的 ``projects`` 数据卷（``<projects_dir>/_imports/``），
  既不引入数据库依赖，也能在容器重启后保留历史；
- 写入使用「先写临时文件再 rename」的原子替换，避免读到半截 JSON；
- 进度由 ``RAGService.index(progress_cb=...)`` 的批次回调逐批推进。

限制：AIPE 当前是单副本，job 状态是**本机**状态；将来多副本部署时需要把这里换成
共享存储（设计见 ``docs/2026-09-15_RAG_IMPORT_ASYNC_PROGRESS_PLAN.md``）。
"""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

JobStatus = Literal[
    "queued",
    "running",
    "succeeded",
    "failed",
    "canceled",
    "interrupted",
]

# job_id 由服务端生成，也只接受这一种格式——避免把 URL 里的任意字符串拼进文件路径。
JOB_ID_PATTERN = re.compile(r"^imp_[0-9a-f]{12}$")

ACTIVE_STATUSES: tuple[str, ...] = ("queued", "running")
TERMINAL_STATUSES: tuple[str, ...] = (
    "succeeded",
    "failed",
    "canceled",
    "interrupted",
)


def utc_now() -> str:
    """统一使用秒级 ISO-8601 UTC（与前端展示无关，仅用于排序与耗时计算）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


@dataclass
class ImportJob:
    job_id: str
    collection: str
    total: int
    batch_size: int
    concurrency: int
    status: JobStatus = "queued"
    filename: str = ""
    project_id: str | None = None
    scope: str | None = None
    library_name: str | None = None
    source_lang: str | None = None
    target_lang: str | None = None
    done: int = 0
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    updated_at: str = field(default_factory=utc_now)
    finished_at: str | None = None
    error: dict[str, Any] | None = None

    def touch(self) -> None:
        self.updated_at = utc_now()

    def finish(self, status: JobStatus, *, error: dict[str, Any] | None = None) -> None:
        self.status = status
        self.error = error
        self.finished_at = utc_now()
        self.updated_at = self.finished_at

    def _rate(self) -> float | None:
        """平均速率（行/秒，未取整）。用累计平均，进程重启后依然能算出来。"""
        started = _parse_ts(self.started_at)
        if started is None or self.done <= 0:
            return None
        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        if elapsed <= 0:
            return None
        return self.done / elapsed

    def throughput(self) -> float | None:
        rate = self._rate()
        return None if rate is None else round(rate, 1)

    def eta_seconds(self) -> int | None:
        if self.status in TERMINAL_STATUSES:
            return None
        rate = self._rate()
        if not rate or rate <= 0 or self.done >= self.total:
            return None
        return max(0, int((self.total - self.done) / rate))

    def to_dict(self) -> dict[str, Any]:
        total = max(self.total, 0)
        percent = round(self.done / total * 100, 1) if total else 0.0
        return {
            "job_id": self.job_id,
            "status": self.status,
            "collection": self.collection,
            "project_id": self.project_id,
            "scope": self.scope,
            "library_name": self.library_name,
            "filename": self.filename,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "total": self.total,
            "done": self.done,
            "percent": min(percent, 100.0),
            "batch_size": self.batch_size,
            "concurrency": self.concurrency,
            "throughput_rows_per_second": self.throughput(),
            "eta_seconds": self.eta_seconds(),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ImportJob":
        known = {field_name for field_name in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        data = {key: value for key, value in payload.items() if key in known}
        data.setdefault("job_id", "")
        data.setdefault("collection", "")
        data.setdefault("total", 0)
        data.setdefault("batch_size", 0)
        data.setdefault("concurrency", 0)
        status = str(data.get("status") or "queued")
        data["status"] = status if status in TERMINAL_STATUSES + ACTIVE_STATUSES else "failed"
        return cls(**data)


class ImportJobStore:
    """基于文件系统的 job 存储；单进程内用锁串行化读写。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._lock = threading.Lock()

    def _path(self, job_id: str) -> Path:
        return self.root / f"{job_id}.json"

    @staticmethod
    def is_valid_job_id(job_id: str) -> bool:
        return bool(JOB_ID_PATTERN.match(job_id or ""))

    def create(self, **kwargs: Any) -> ImportJob:
        job = ImportJob(job_id=f"imp_{uuid.uuid4().hex[:12]}", **kwargs)
        self.save(job)
        return job

    def create_if_idle(self, *, collection: str, **kwargs: Any) -> ImportJob | None:
        """在锁内完成「检查是否有活动任务 + 创建」，避免并发上传同时通过检查。"""
        with self._lock:
            if self._active_for_collection_locked(collection) is not None:
                return None
            job = ImportJob(job_id=f"imp_{uuid.uuid4().hex[:12]}", collection=collection, **kwargs)
            self._write_locked(job)
            return job

    def save(self, job: ImportJob) -> None:
        with self._lock:
            self._write_locked(job)

    def _write_locked(self, job: ImportJob) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        target = self._path(job.job_id)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(job.to_dict(), ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        os.replace(tmp, target)

    def get(self, job_id: str) -> ImportJob | None:
        if not self.is_valid_job_id(job_id):
            return None
        path = self._path(job_id)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        return ImportJob.from_dict(payload)

    def list(
        self,
        *,
        project_id: str | None = None,
        collection: str | None = None,
        statuses: Iterable[str] | None = None,
        limit: int = 20,
    ) -> list[ImportJob]:
        if not self.root.exists():
            return []
        wanted = set(statuses) if statuses is not None else None
        jobs: list[ImportJob] = []
        for path in self.root.glob("imp_*.json"):
            job = self.get(path.stem)
            if job is None:
                continue
            if project_id is not None and job.project_id != project_id:
                continue
            if collection is not None and job.collection != collection:
                continue
            if wanted is not None and job.status not in wanted:
                continue
            jobs.append(job)
        jobs.sort(key=lambda item: item.created_at, reverse=True)
        return jobs[: max(1, limit)]

    def active_for_collection(self, collection: str) -> ImportJob | None:
        with self._lock:
            return self._active_for_collection_locked(collection)

    def _active_for_collection_locked(self, collection: str) -> ImportJob | None:
        jobs = self.list(collection=collection, statuses=ACTIVE_STATUSES, limit=1)
        return jobs[0] if jobs else None

    def mark_interrupted(self) -> int:
        """进程启动时回收上次运行遗留的活动 job（避免页面永远显示进行中）。"""
        if not self.root.exists():
            return 0
        recovered = 0
        for path in self.root.glob("imp_*.json"):
            job = self.get(path.stem)
            if job is None or job.status not in ACTIVE_STATUSES:
                continue
            job.finish(
                "interrupted",
                error={
                    "code": "import_interrupted",
                    "message": "服务重启导致入库中断，请重新上传（重复上传不会产生重复条目）",
                },
            )
            self.save(job)
            recovered += 1
        return recovered


_store: ImportJobStore | None = None
_store_lock = threading.Lock()


def get_import_job_store() -> ImportJobStore:
    global _store
    with _store_lock:
        if _store is None:
            from app.config import get_settings

            settings = get_settings()
            _store = ImportJobStore(Path(settings.projects_dir) / "_imports")
        return _store


def reset_import_job_store() -> None:
    """测试用：清空单例。"""
    global _store
    with _store_lock:
        _store = None
