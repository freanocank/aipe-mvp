from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Literal

from app.config import get_settings
from app.schemas.knowledge_base import KnowledgeFileSummary
from app.schemas.rag import CorpusEntry
from app.utils.knowledge_parser import KnowledgeChunk
from app.utils.text_utils import read_strict_json

KnowledgeBaseType = Literal["game", "l10n"]
KnowledgeScope = Literal["game_kb", "l10n_kb"]

_SCOPE_BY_TYPE: dict[KnowledgeBaseType, KnowledgeScope] = {
    "game": "game_kb",
    "l10n": "l10n_kb",
}
_TYPE_BY_SCOPE: dict[KnowledgeScope, KnowledgeBaseType] = {
    scope: kb_type for kb_type, scope in _SCOPE_BY_TYPE.items()
}
_NAMES: dict[KnowledgeBaseType, str] = {
    "game": "游戏知识库",
    "l10n": "本地化知识库",
}


class KnowledgeBaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class KnowledgeFile:
    id: str
    kb_type: KnowledgeBaseType
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    chunks: int
    uploaded_at: str
    source_lang: str | None = None
    target_lang: str | None = None
    # 停用后保留记录但不再参与检索，便于"先撤下、后确认删除"。
    disabled: bool = False
    # 用户可改的显示名称；为空时界面回落到 filename。
    alias: str | None = None

    @property
    def display_name(self) -> str:
        return (self.alias or "").strip() or self.filename


@dataclass(frozen=True)
class KnowledgeBase:
    id: KnowledgeScope
    kb_type: KnowledgeBaseType
    name: str
    collection: str
    files: tuple[KnowledgeFile, ...]

    @property
    def chunks(self) -> int:
        return sum(item.chunks for item in self.files)


def normalize_kb_type(value: str) -> KnowledgeBaseType:
    normalized = value.strip().lower()
    aliases = {
        "game": "game",
        "game_kb": "game",
        "l10n": "l10n",
        "l10n_kb": "l10n",
        "localization": "l10n",
    }
    resolved = aliases.get(normalized)
    if resolved is None:
        raise KnowledgeBaseError("type 仅支持 game 或 l10n")
    return resolved  # type: ignore[return-value]


def scope_to_kb_type(scope: KnowledgeScope) -> KnowledgeBaseType:
    return _TYPE_BY_SCOPE[scope]


class KnowledgeBaseRegistry:
    def __init__(
        self,
        path: str | Path,
        *,
        game_collection: str,
        l10n_collection: str,
    ):
        self.path = Path(path)
        self.collections: dict[KnowledgeBaseType, str] = {
            "game": game_collection,
            "l10n": l10n_collection,
        }
        self._lock = Lock()
        # All KB writes share this lock, including upload, alias/disable and delete.
        self.operation_lock = asyncio.Lock()

    @contextmanager
    def try_claim(self) -> Iterator[bool]:
        """Across processes, use a stable inode independent of registry replacement."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(self.path.suffix + ".lock").open("ab") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    def get(self, kb_type: KnowledgeBaseType) -> KnowledgeBase:
        files = tuple(item for item in self._read() if item.kb_type == kb_type)
        return KnowledgeBase(
            id=_SCOPE_BY_TYPE[kb_type],
            kb_type=kb_type,
            name=_NAMES[kb_type],
            collection=self.collections[kb_type],
            files=files,
        )

    def list(self) -> list[KnowledgeBase]:
        return [self.get("game"), self.get("l10n")]

    def prepare_file(
        self,
        *,
        kb_type: KnowledgeBaseType,
        filename: str,
        content_type: str,
        raw: bytes,
        chunks: int,
        source_lang: str | None,
        target_lang: str | None,
    ) -> KnowledgeFile:
        digest = hashlib.sha256(raw).hexdigest()
        file_id = f"{kb_type}_{digest[:20]}"
        return KnowledgeFile(
            id=file_id,
            kb_type=kb_type,
            filename=filename,
            content_type=content_type,
            size_bytes=len(raw),
            sha256=digest,
            chunks=chunks,
            uploaded_at=datetime.now(UTC).isoformat(),
            source_lang=source_lang,
            target_lang=target_lang,
        )

    def save_file(self, record: KnowledgeFile) -> bool:
        with self._lock:
            items = self._read_unlocked()
            existing = next((item for item in items if item.id == record.id), None)
            if existing is not None:
                return True
            items.append(record)
            self._write_unlocked(items)
            return False

    def source_path(self, record: KnowledgeFile) -> Path:
        directory = hashlib.sha256(record.id.encode()).hexdigest()
        version = hashlib.sha256(record.sha256.encode()).hexdigest()
        return self.path.parent / ".knowledge_sources" / directory / f"{version}.md"

    def save_source(self, record: KnowledgeFile, raw: bytes) -> None:
        if Path(record.filename).suffix.lower() not in {".md", ".markdown"}:
            return
        path = self.source_path(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        try:
            temp.write_bytes(raw)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)

    @contextmanager
    def staged_source(self, record: KnowledgeFile, raw: bytes) -> Iterator[None]:
        """Only discard this operation's new immutable copy on rollback."""
        path = self.source_path(record)
        existed = path.exists()
        self.save_source(record, raw)
        try:
            yield
        except BaseException:
            if not existed:
                path.unlink(missing_ok=True)
            raise

    def replace_content_record(self, record: KnowledgeFile) -> None:
        with self._lock:
            items = self._read_unlocked()
            if not any(item.id == record.id for item in items):
                raise KnowledgeBaseError("知识库文件不存在")
            self._write_unlocked([record if item.id == record.id else item for item in items])

    def available_upload_record(self, record: KnowledgeFile) -> KnowledgeFile:
        items = self.get(record.kb_type).files
        existing = next((item for item in items if item.sha256 == record.sha256), None)
        if existing:
            return existing
        # Editing preserves the file ID. A later upload of its original content
        # must not overwrite the edited file just because its old hash matches ID.
        if any(item.id == record.id for item in items):
            return replace(record, id=f"{record.id}_{uuid.uuid4().hex[:8]}")
        return record

    def update_file(
        self,
        file_id: str,
        *,
        alias: str | None = None,
        disabled: bool | None = None,
    ) -> KnowledgeFile:
        """按 id 就地修改别名 / 停用状态；记录不存在时报错而不是静默通过。"""

        with self._lock:
            items = self._read_unlocked()
            target = next((item for item in items if item.id == file_id), None)
            if target is None:
                raise KnowledgeBaseError(f"知识库文件不存在: {file_id}")
            updated = replace(
                target,
                alias=target.alias if alias is None else alias,
                disabled=target.disabled if disabled is None else disabled,
            )
            self._write_unlocked([updated if item.id == file_id else item for item in items])
            return updated

    def remove_file(self, file_id: str) -> KnowledgeFile:
        """删除注册记录并返回被删项，供调用方同步清理向量。"""

        with self._lock:
            items = self._read_unlocked()
            target = next((item for item in items if item.id == file_id), None)
            if target is None:
                raise KnowledgeBaseError(f"知识库文件不存在: {file_id}")
            self._write_unlocked([item for item in items if item.id != file_id])
            shutil.rmtree(self.source_path(target).parent, ignore_errors=True)
            return target

    def disabled_ids(self, kb_type: KnowledgeBaseType) -> set[str]:
        return {
            item.id
            for item in self._read()
            if item.kb_type == kb_type and item.disabled
        }

    def _read(self) -> list[KnowledgeFile]:
        with self._lock:
            return self._read_unlocked()

    def _read_unlocked(self) -> list[KnowledgeFile]:
        if not self.path.exists():
            return []
        try:
            raw = read_strict_json(self.path.read_bytes())
            if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("files"), list):
                raise ValueError("unsupported registry schema")
            items = []
            for item in raw["files"]:
                KnowledgeFileSummary.model_validate(item, strict=True)
                items.append(KnowledgeFile(**item))
        except (OSError, TypeError, ValueError) as exc:
            raise KnowledgeBaseError("知识库注册表读取失败，请检查文件格式") from exc
        if len({item.id for item in items}) != len(items):
            raise KnowledgeBaseError("知识库注册表存在重复文件 ID")
        return sorted(items, key=lambda item: (item.kb_type, item.uploaded_at, item.id))

    def _write_unlocked(self, items: list[KnowledgeFile]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(
                {"version": 1, "files": [asdict(item) for item in items]},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)


def chunks_to_corpus_entries(
    chunks: list[KnowledgeChunk],
    *,
    file: KnowledgeFile,
) -> list[CorpusEntry]:
    entries: list[CorpusEntry] = []
    for index, chunk in enumerate(chunks):
        context_parts = [part for part in (chunk.title,) if part]
        if chunk.page is not None:
            context_parts.append(f"page={chunk.page}")
        if chunk.row is not None:
            context_parts.append(f"row={chunk.row}")
        metadata: dict[str, str | int | float | bool | None] = {
            "kind": "knowledge_chunk",
            "kb_type": file.kb_type,
            "kb_scope": _SCOPE_BY_TYPE[file.kb_type],
            "file_id": file.id,
            "filename": file.filename,
            "chunk_index": index,
            "title": chunk.title,
            "page": chunk.page,
            "row": chunk.row,
            "source_lang": file.source_lang,
            "target_lang": file.target_lang,
            "disabled": file.disabled,
        }
        entries.append(
            CorpusEntry(
                source=chunk.text,
                target=chunk.text,
                context=" · ".join(context_parts) or None,
                idempotency_key=f"knowledge:{file.kb_type}:{file.id}:{index}",
                metadata=metadata,
            )
        )
    return entries


_registry: KnowledgeBaseRegistry | None = None


def get_knowledge_base_registry() -> KnowledgeBaseRegistry:
    global _registry
    if _registry is None:
        settings = get_settings()
        _registry = KnowledgeBaseRegistry(
            Path(settings.projects_dir) / ".knowledge_bases.json",
            game_collection=settings.rag_game_kb_collection,
            l10n_collection=settings.rag_l10n_kb_collection,
        )
    return _registry


def reset_knowledge_base_registry() -> None:
    global _registry
    _registry = None


__all__ = [
    "KnowledgeBase",
    "KnowledgeBaseError",
    "KnowledgeBaseRegistry",
    "KnowledgeBaseType",
    "KnowledgeFile",
    "KnowledgeScope",
    "chunks_to_corpus_entries",
    "get_knowledge_base_registry",
    "normalize_kb_type",
    "reset_knowledge_base_registry",
    "scope_to_kb_type",
]
