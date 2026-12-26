from __future__ import annotations

import fcntl
import json
import logging
import uuid
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Literal

from app.config import get_settings
from app.utils.text_utils import checked_text, read_strict_json

logger = logging.getLogger(__name__)

RAGLibraryScope = Literal["global", "special"]
MAX_LIBRARY_NAME = 100


class RAGLibraryError(RuntimeError):
    pass


class RAGLibraryConflict(RAGLibraryError):
    """An update would make two libraries indistinguishable."""


class RAGLibraryNotFound(RAGLibraryError):
    """No registered library has this id."""


def normalize_library_name(name: str) -> str:
    try:
        normalized = " ".join(checked_text(name).split())
    except ValueError as exc:
        raise RAGLibraryError("库名称必须为有效文本") from exc
    if not normalized or len(normalized) > MAX_LIBRARY_NAME:
        raise RAGLibraryError(f"库名称必须为 1 至 {MAX_LIBRARY_NAME} 个字符")
    return normalized


@dataclass(frozen=True)
class RAGLibrary:
    id: str
    name: str
    scope: RAGLibraryScope
    collection: str
    # 停用后保留注册记录，但不再参与检索；别名替代默认库名展示。
    disabled: bool = False
    alias: str | None = None
    owner_project_id: str | None = None

    def __post_init__(self) -> None:
        if self.scope not in ("global", "special") or not isinstance(self.disabled, bool):
            raise RAGLibraryError("语料库作用域或状态无效")
        try:
            for value in (self.id, self.name, self.collection):
                if not checked_text(value).strip():
                    raise ValueError("empty field")
            for value in (self.alias, self.owner_project_id):
                if value is not None:
                    checked_text(value)
        except ValueError as exc:
            raise RAGLibraryError("语料库字段必须为有效文本") from exc

    @property
    def display_name(self) -> str:
        return (self.alias or "").strip() or self.name


def default_global_library(items: Sequence[RAGLibrary]) -> RAGLibrary | None:
    """Use registration order, independent of the display sort order."""
    return next((item for item in items if item.scope == "global" and not item.disabled), None)


class RAGLibraryRegistry:
    """Persistent mapping from user-facing RAG libraries to Qdrant collections."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = Lock()

    @contextmanager
    def _writing(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.with_suffix(".lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def list(self) -> list[RAGLibrary]:
        with self._lock:
            return self._read()

    def resolve(self, scope: RAGLibraryScope, library_id: str | None = None) -> RAGLibrary:
        """按 id 取库；没给 id 时退回该作用域下的第一个库。

        ``global`` 不再是单例——每次上传都可以是一个具名库（见 ``prepare``）。
        所以调用方给了 ``library_id`` 就必须认它，否则永远只命中第一个。
        """
        items = self.list()
        normalized_id = (library_id or "").strip()
        if normalized_id:
            match = next(
                (item for item in items if item.scope == scope and item.id == normalized_id),
                None,
            )
            if match is None:
                raise RAGLibraryError(
                    "专项库不存在" if scope == "special" else "通用语料库不存在"
                )
            return match
        if scope == "special":
            raise RAGLibraryError("请选择专项库")
        match = default_global_library(items)
        if match is None:
            raise RAGLibraryError("global RAG 作用域未配置")
        return match

    def prepare(self, scope: RAGLibraryScope, name: str, owner_project_id: str | None = None) -> tuple[RAGLibrary, bool]:
        normalized_name = normalize_library_name(name)
        with self._lock:
            items = self._read()
            # 两个作用域同一套规则：同名（同作用域、忽略大小写）就复用——这是
            # 「追加语料」的语义；名字不同就是一个新库。过去 global 被写成单例，
            # 于是第二次上传只是把第一个库改了名，用户没法拥有多个具名库。
            existing = next(
                (
                    item
                    for item in items
                    if item.scope == scope and item.owner_project_id == owner_project_id and item.display_name.casefold() == normalized_name.casefold()
                ),
                None,
            )
            if existing:
                return existing, True
            library_id = f"{scope}_{uuid.uuid4().hex[:12]}"
            return RAGLibrary(
                id=library_id,
                name=normalized_name,
                scope=scope,
                collection=f"rag_{library_id}",
                owner_project_id=owner_project_id,
            ), False

    def save(self, library: RAGLibrary) -> RAGLibrary:
        """登记新库。追加语料不能用导入前的旧快照覆盖并发改名、停用或删除。"""
        with self._writing():
            items, deleted = self.snapshot()
            if library.collection in deleted:
                raise RAGLibraryError("语料库已被删除，请重新上传")
            for item in items:
                if item.id == library.id:
                    if item.collection != library.collection:
                        raise RAGLibraryError("同一语料库不能绑定不同的 collection")
                    return item
                if item.collection == library.collection or _same_name(item, library):
                    raise RAGLibraryError("同名语料库已存在，请刷新后重试")
            self._write([*items, library], deleted=deleted)
            return library

    def register_collection(
        self,
        *,
        name: str,
        collection: str,
        scope: RAGLibraryScope = "global",
        owner_project_id: str | None = None,
    ) -> tuple[RAGLibrary, bool]:
        """把一个**已存在**的 collection 纳管成库，返回 (库, 是否本来就注册过)。

        与 ``prepare`` 的区别：``prepare`` 会生成新的 collection 名，这里沿用传入
        的那个——把历史项目私有库升格成具名库时，数据一条都不用搬。
        幂等：同一个 collection 已注册就直接返回它。
        """
        normalized_name = " ".join(str(name or "").strip().split())
        normalized_collection = str(collection or "").strip()
        if not normalized_collection:
            raise RAGLibraryError("collection 不能为空")
        with self._writing():
            items, deleted = self.snapshot()
            if normalized_collection in deleted:
                raise RAGLibraryError("已删除的语料库不能自动纳管")
            existing = next(
                (item for item in items if item.collection == normalized_collection), None
            )
            if existing is not None:
                return existing, True
            library = RAGLibrary(
                id=f"{scope}_{uuid.uuid4().hex[:12]}",
                name=(normalized_name or normalized_collection)[:MAX_LIBRARY_NAME],
                scope=scope,
                collection=normalized_collection,
                owner_project_id=owner_project_id,
            )
            library = _distinct_legacy_name(library, items)
            self._write([*items, library], deleted=deleted)
            return library, False

    def deleted_collections(self) -> set[str]:
        return self.snapshot()[1]

    def claim_project_collection(self, collection: str, project_id: str) -> None:
        """Preserve a legacy project's private collection and its existing alias."""
        with self._writing():
            items = self._read()
            for index, item in enumerate(items):
                if item.collection == collection and item.owner_project_id is None:
                    claimed = replace(item, scope="special", owner_project_id=project_id)
                    items[index] = _distinct_legacy_name(claimed, items)
                    self._write(items)
                    return

    def _write(self, items: list[RAGLibrary], *, deleted: set[str] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deleted = self.deleted_collections() if deleted is None else deleted
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps({"version": 1, "items": [asdict(item) for item in items], "deleted_collections": sorted(deleted)}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def update(
        self,
        library_id: str,
        *,
        alias: str | None = None,
        disabled: bool | None = None,
        clear_alias: bool = False,
    ) -> RAGLibrary:
        """按 id 就地修改显示名称 / 停用状态（专项库改名不再新建库）。

        ``alias=None`` 的语义是「不改名」——所以「把名字改回默认」必须用
        ``clear_alias=True`` 单独表达，否则前端传 null 会被当成没改。
        """

        with self._writing():
            items = self._read()
            target = next((item for item in items if item.id == library_id), None)
            if target is None:
                raise RAGLibraryNotFound("RAG 库不存在")
            normalized_alias = None
            apply_alias = clear_alias
            if alias is not None:
                normalized_alias = normalize_library_name(alias)
                apply_alias = True
            updated = replace(
                target,
                alias=normalized_alias if apply_alias else target.alias,
                disabled=target.disabled if disabled is None else disabled,
            )
            if apply_alias and any(_same_name(item, updated) for item in items if item.id != library_id):
                raise RAGLibraryConflict("同名语料库已存在")
            self._write([updated if item.id == library_id else item for item in items])
            return updated

    def delete(self, library_id: str) -> RAGLibrary:
        """删除注册记录并返回被删项，供调用方清理 Qdrant collection。"""

        with self._writing():
            items = self._read()
            target = next((item for item in items if item.id == library_id), None)
            if target is None:
                raise RAGLibraryNotFound("RAG 库不存在")
            self._write([item for item in items if item.id != library_id],
                        deleted=self.deleted_collections() | {target.collection})
            return target

    def disabled_collections(self, scope: RAGLibraryScope | None = None) -> set[str]:
        return {
            item.collection
            for item in self.list()
            if item.disabled and (scope is None or item.scope == scope)
        }

    def _read(self) -> list[RAGLibrary]:
        return self.snapshot()[0]

    def snapshot(self) -> tuple[list[RAGLibrary], set[str]]:
        """一次原子读取同时取得登记项和已解除绑定的历史 collection。"""
        try:
            raw = read_strict_json(self.path.read_bytes())
            if not isinstance(raw, dict) or not isinstance(raw.get("items"), list):
                raise TypeError("registry")
            version = raw.get("version", 1)
            if type(version) is not int or version != 1:
                raise ValueError("version")
            items = [RAGLibrary(**item) for item in raw["items"]]
            deleted = raw.get("deleted_collections", [])
            if not isinstance(deleted, list) or not all(isinstance(name, str) and name.strip() for name in deleted):
                raise ValueError("deleted_collections")
        except FileNotFoundError:
            return [], set()
        except (OSError, TypeError, ValueError) as exc:
            raise RAGLibraryError("RAG 库注册表读取失败") from exc
        names = {item.collection for item in items}
        if len({item.id for item in items}) != len(items) or len(names) != len(items) or names.intersection(deleted):
            raise RAGLibraryError("RAG 库注册表内容冲突")
        return items, set(deleted)


def _distinct_legacy_name(library: RAGLibrary, items: list[RAGLibrary]) -> RAGLibrary:
    """Keep every legacy collection accessible when old projects shared a display name."""
    used = {
        item.display_name.casefold() for item in items
        if item.id != library.id and item.scope == library.scope and item.owner_project_id == library.owner_project_id
    }
    base = library.display_name
    if base.casefold() not in used:
        return library
    number = 2
    while True:
        suffix = f" ({number})"
        candidate = base[:MAX_LIBRARY_NAME - len(suffix)].rstrip() + suffix
        if candidate.casefold() not in used:
            return replace(library, alias=candidate)
        number += 1


def _same_name(left: RAGLibrary, right: RAGLibrary) -> bool:
    return (left.scope == right.scope and left.owner_project_id == right.owner_project_id
            and left.display_name.casefold() == right.display_name.casefold())


_registry: RAGLibraryRegistry | None = None


def get_rag_library_registry() -> RAGLibraryRegistry:
    global _registry
    if _registry is None:
        _registry = RAGLibraryRegistry(Path(get_settings().projects_dir) / ".rag_libraries.json")
    return _registry


def adopt_collections(
    pairs: Iterable[tuple[str, str]],
    *,
    existing_collections: Collection[str] | None = None,
    owner_by_collection: Mapping[str, str] | None = None,
) -> list[RAGLibrary]:
    """把一批**已存在的 collection** 纳管成具名库，返回这次新纳管的那些。

    参数是 ``(显示名, collection)`` 序列。只写注册表，**数据一条都不搬**；幂等。

    为什么需要它：历史项目的语料库只写在项目档案的 ``qdrant_collection`` 里，
    没进库表——于是它没有名字可改，也没法被别的项目引用。纳管之后它就是一个
    正常的库，可以改名、可以被勾选。

    ``existing_collections`` 给定时只纳管真实存在的：历史档案里可能留着指向
    已删 collection 的名字，收进库表只会变成选不中、查不到的噪音。
    """
    registry = get_rag_library_registry()
    adopted: list[RAGLibrary] = []
    deleted = registry.deleted_collections()
    for name, collection in pairs:
        normalized = str(collection or "").strip()
        if not normalized or normalized in deleted:
            continue
        if existing_collections is not None and normalized not in existing_collections:
            continue
        try:
            # Publish ownership with the first write, including when startup gets interrupted.
            owner = (owner_by_collection or {}).get(normalized)
            library, existed = registry.register_collection(
                name=name, collection=normalized, scope="special" if owner else "global",
                owner_project_id=owner,
            )
        except RAGLibraryError as exc:
            # 单个库纳管失败不该拖垮启动；下一次启动会再试一遍。
            logger.warning("纳管语料库失败 %s（%s）: %s", normalized, name, exc)
            continue
        if not existed:
            adopted.append(library)
    return adopted


def reset_rag_library_registry() -> None:
    global _registry
    _registry = None


def resolve_collections(
    library_ids: Sequence[str] | None,
    fallback_collection: str | None,
    *,
    registry: RAGLibraryRegistry | None = None,
) -> list[str]:
    """算出一次检索该查哪些 collection。

    优先用档案里的 ``rag_library_ids``（用户在项目语料库卡片上勾的那些）。

    ``None`` 与 ``[]`` 语义不同，别合并：
    - ``None`` = 从没设置过 → 回落到项目自己的 ``qdrant_collection``（历史项目
      的既有行为；纳管之后那条也已经在库表里了）；
    - ``[]`` = 用户显式一个都不勾 → 就是不要 RAG 参考，不回落。

    停用的库直接跳过：停用只影响检索，记录和 collection 都留着。
    返回去重后的列表，顺序保持用户勾选的顺序。
    """
    selected, _ = resolve_project_collections(library_ids, fallback_collection, None, registry=registry)
    return selected


def resolve_project_collections(
    library_ids: Sequence[str] | None,
    fallback_collection: str | None,
    reference_collection: str | None,
    *,
    registry: RAGLibraryRegistry | None = None,
) -> tuple[list[str], str | None]:
    """Use one registry snapshot for both translation memories and reference material."""
    items, deleted = (registry or get_rag_library_registry()).snapshot()
    excluded = deleted | {item.collection for item in items if item.disabled}
    reference = (reference_collection or "").strip()
    active_reference = reference if reference and reference not in excluded else None
    if library_ids is None:
        fallback = (fallback_collection or "").strip()
        return ([fallback] if fallback and fallback not in excluded else []), active_reference
    by_id = {item.id: item.collection for item in items}
    selected = dict.fromkeys(
        name for key in library_ids if (name := by_id.get(str(key).strip())) and name not in excluded
    )
    return list(selected), active_reference
