"""术语服务：加载 / 索引 / 命中匹配。

不再做"前置占位 + 后置校验 + 硬替换"。术语命中结果以参考段形式注入 Prompt，
由 LLM 结合语境决定是否采用，以避免出现僵硬的逐词替换。
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
from dataclasses import dataclass, field

from app.errors import TerminologyError
from app.schemas.terminology import TermEntry

logger = logging.getLogger(__name__)


def term_key(text: str) -> str:
    """Use the same Unicode equivalence for matching, lookup and reporting."""
    return unicodedata.normalize("NFC", text.strip()).casefold()


@dataclass(frozen=True)
class _TermIndex:
    variants: dict[str, list[TermEntry]] = field(default_factory=dict)
    lengths: dict[str, tuple[int, ...]] = field(default_factory=dict)
    candidates: tuple[TermEntry, ...] = ()
    categories: dict[str, list[TermEntry]] = field(default_factory=dict)
    duplicate_count: int = 0
    digest: str | None = None


class TerminologyService:
    """Build a new index off to the side, then publish it in one assignment."""

    def __init__(self) -> None:
        self._index = _TermIndex()
        self._pairs: dict[tuple[str, str], TerminologyService] = {}

    def for_pair(self, source_lang: str | None, target_lang: str | None) -> TerminologyService:
        """The legacy global API defaults to zh-en. Other pairs must not overwrite it."""
        key = (source_lang or "zh", target_lang or "en")
        if key == ("zh", "en"):
            return self
        if key not in self._pairs:
            return self._pairs.setdefault(key, TerminologyService())
        return self._pairs[key]

    def load(self, entries: list[TermEntry] | list[dict]) -> None:
        candidates = []
        for raw in entries:
            entry = raw if isinstance(raw, TermEntry) else TermEntry(**raw)
            src, tgt = unicodedata.normalize("NFC", entry.source.strip()), entry.target.strip()
            if src and tgt:
                candidates.append(entry.model_copy(update={"source": src, "target": tgt}))
        candidates.sort(key=lambda e: (
            -len(e.source), term_key(e.source), e.source, e.target.casefold(), e.target,
            e.category or "", e.notes or "", e.table or "",
        ))

        variants: dict[str, list[TermEntry]] = {}
        categories: dict[str, list[TermEntry]] = {}
        spellings: dict[tuple, str] = {}
        seen: set[tuple] = set()
        for entry in candidates:
            key = term_key(entry.source)
            # Preserve legacy case-insensitive spelling deduplication, but never
            # discard a different category, note or named table with that spelling.
            sense = (key, entry.category, entry.notes)
            if not entry.table and spellings.setdefault(sense, entry.source) != entry.source:
                continue
            identity = (entry.source, entry.target, entry.category, entry.notes, entry.table)
            if identity in seen:
                continue
            seen.add(identity)
            variants.setdefault(key, []).append(entry)
            if entry.category:
                categories.setdefault(entry.category, []).append(entry)

        lengths: dict[str, set[int]] = {}
        for key in variants:
            lengths.setdefault(key[0], set()).add(len(key))
        choices = tuple(item for group in variants.values() for item in group)
        digest = hashlib.sha256()
        for choice in choices:
            digest.update(choice.model_dump_json().encode())
        self._index = _TermIndex(
            variants=variants,
            lengths={ch: tuple(sorted(sizes, reverse=True)) for ch, sizes in lengths.items()},
            candidates=choices,
            categories=categories,
            duplicate_count=len(candidates) - len(variants),
            digest=digest.hexdigest() if choices else None,
        )
        logger.info(
            "术语表加载完成: total=%d, repeated_sources=%d, categories=%d",
            len(variants), self.duplicate_count, len(categories),
        )

    @property
    def digest(self) -> str | None:
        return self._index.digest

    @property
    def loaded(self) -> bool:
        return bool(self._index.variants)

    @property
    def duplicate_count(self) -> int:
        return self._index.duplicate_count

    @property
    def candidates(self) -> tuple[TermEntry, ...]:
        return self._index.candidates

    @property
    def entries(self) -> list[TermEntry]:
        """Canonical lookup view, one entry per source for legacy consumers."""
        return [choices[0] for choices in self._index.variants.values()]

    @property
    def term_dict(self) -> dict[str, str]:
        return {entry.source: entry.target for entry in self.entries}

    @property
    def term_categories(self) -> dict[str, list[TermEntry]]:
        return self._index.categories

    def find_matches(self, text: str) -> list[TermEntry]:
        """Longest non-overlapping matches, in text order, with all variants."""
        index = self._index
        if not text or not index.variants:
            return []
        normalized = unicodedata.normalize("NFC", text)
        folded = normalized.casefold()
        # A single character can fold to multiple code points, e.g. ß → ss.
        # Neither a start nor an end may split one of these expansions.
        inside: set[int] = set()
        if len(normalized) != len(folded):
            start = 0
            for char in normalized:
                end = start + len(char.casefold())
                inside.update(range(start + 1, end))
                start = end

        matches = []
        seen = set()
        i = 0
        while i < len(folded):
            if i in inside:
                i += 1
                continue
            for size in index.lengths.get(folded[i], ()):
                end = i + size
                if end > len(folded) or end in inside:
                    continue
                key = folded[i:end]
                if key in index.variants:
                    if key not in seen:
                        seen.add(key)
                        matches.extend(index.variants[key])
                    i = end
                    break
            else:
                i += 1
        return matches

    def to_entries(self) -> list[TermEntry]:
        return self.entries

    def lookup(self, source: str) -> str | None:
        variants = self._index.variants.get(term_key(source))
        return variants[0].target if variants else None


# ---------- 模块级单例 ----------

_singleton: TerminologyService | None = None


def get_terminology_service() -> TerminologyService:
    global _singleton
    if _singleton is None:
        _singleton = TerminologyService()
    return _singleton


def reset_terminology_service() -> None:
    """测试用：清空单例状态。"""
    global _singleton
    _singleton = None


__all__ = [
    "TerminologyError",
    "TerminologyService",
    "get_terminology_service",
    "reset_terminology_service",
    "term_key",
]
