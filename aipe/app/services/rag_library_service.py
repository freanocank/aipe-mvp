from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Collection, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Lock
from typing import Literal

from app.config import get_settings

logger = logging.getLogger(__name__)

RAGLibraryScope = Literal["global", "special"]
_NAME_RE = re.compile(r"\S")


class RAGLibraryError(RuntimeError):
    pass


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

    @property
    def display_name(self) -> str:
        return (self.alias or "").strip() or self.name


class RAGLibraryRegistry:
    """Persistent mapping from user-facing RAG libraries to Qdrant collections."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = Lock()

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
        match = next((item for item in items if item.scope == "global"), None)
        if match is None:
            raise RAGLibraryError("global RAG 作用域未配置")
        return match

    def prepare(self, scope: RAGLibraryScope, name: str, owner_project_id: str | None = None) -> tuple[RAGLibrary, bool]:
        normalized_name = " ".join(name.strip().split())
        if not normalized_name or len(normalized_name) > 100 or not _NAME_RE.search(normalized_name):
            raise RAGLibraryError("库名称必须为 1 至 100 个字符")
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

    def save(self, library: RAGLibrary) -> None:
        with self._lock:
            items = self._read()
            # 按 id upsert。过去 global 分支是「先清掉所有 global 再放进去」——
            # 在 global 允许多个具名库之后，那等于把别的库删了。
            # 同名去重交给 prepare（按 作用域+名字 找），save 只管落盘。
            #
            # 更新时**原地替换**而不是挪到末尾：``resolve("global")`` 不带 id 时
            # 取第一个，顺序若随保存历史漂移，兜底结果就不可预期了。
            if any(item.id == library.id for item in items):
                items = [library if item.id == library.id else item for item in items]
            else:
                items = [*items, library]
            self._write(items)

    def register_collection(
        self,
        *,
        name: str,
        collection: str,
        scope: RAGLibraryScope = "global",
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
        with self._lock:
            items = self._read()
            existing = next(
                (item for item in items if item.collection == normalized_collection), None
            )
            if existing is not None:
                return existing, True
            library = RAGLibrary(
                id=f"{scope}_{uuid.uuid4().hex[:12]}",
                name=(normalized_name or normalized_collection)[:100],
                scope=scope,
                collection=normalized_collection,
            )
            self._write([*items, library])
            return library, False

    def deleted_collections(self) -> set[str]:
        if not self.path.exists():
            return set()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return set(raw.get("deleted_collections", []))

    def claim_project_collection(self, collection: str, project_id: str) -> None:
        """Preserve a legacy project's private collection and its existing alias."""
        with self._lock:
            items = self._read()
            self._write([
                replace(item, scope="special", owner_project_id=project_id)
                if item.collection == collection and item.owner_project_id is None else item
                for item in items
            ])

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

        with self._lock:
            items = self._read()
            target = next((item for item in items if item.id == library_id), None)
            if target is None:
                raise RAGLibraryError("RAG 库不存在")
            normalized_alias = None
            apply_alias = clear_alias
            if alias is not None:
                normalized_alias = " ".join(alias.split())
                if len(normalized_alias) > 100 or not _NAME_RE.search(normalized_alias):
                    raise RAGLibraryError("库名称必须为 1 至 100 个字符")
                normalized_alias = normalized_alias or None
                apply_alias = True
            updated = replace(
                target,
                alias=normalized_alias if apply_alias else target.alias,
                disabled=target.disabled if disabled is None else disabled,
            )
            self._write([updated if item.id == library_id else item for item in items])
            return updated

    def delete(self, library_id: str) -> RAGLibrary:
        """删除注册记录并返回被删项，供调用方清理 Qdrant collection。"""

        with self._lock:
            items = self._read()
            target = next((item for item in items if item.id == library_id), None)
            if target is None:
                raise RAGLibraryError("RAG 库不存在")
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
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            values = raw.get("items", [])
            items = [RAGLibrary(**item) for item in values]
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise RAGLibraryError(f"RAG 库注册表读取失败: {exc}") from exc
        # id 必须唯一；global 不再是单例，所以不再限制 global 的个数。
        if len({item.id for item in items}) != len(items):
            raise RAGLibraryError("RAG 库注册表内容冲突")
        return items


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
            library, existed = registry.register_collection(
                name=name, collection=normalized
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
    registry = get_rag_library_registry()
    by_id = {item.id: item for item in registry.list()}
    collections: list[str] = []
    for raw_id in library_ids if library_ids is not None else ():
        library = by_id.get(str(raw_id).strip())
        if library is not None and not library.disabled:
            collections.append(library.collection)
    if library_ids is None and fallback_collection:
        collections.append(str(fallback_collection).strip())
    return list(dict.fromkeys(item for item in collections if item))
