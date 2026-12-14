from __future__ import annotations

import re
from collections.abc import Sequence

SUPPORTED_LANGUAGE_CODES = (
    "zh",
    "en",
    "ja",
    "ko",
    "de",
    "fr",
    "ru",
    "es",
    "pt",
    "tr",
    "th",
    "id",
)
SUPPORTED_LANGUAGE_SET = frozenset(SUPPORTED_LANGUAGE_CODES)
_LANG_RE = re.compile(r"^[a-z]{2,3}$")


class LanguageContractError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_detail(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


def normalize_language_code(value: str, *, field_name: str = "language") -> str:
    normalized = value.strip().lower()
    if not _LANG_RE.fullmatch(normalized) or normalized not in SUPPORTED_LANGUAGE_SET:
        supported = ", ".join(SUPPORTED_LANGUAGE_CODES)
        raise ValueError(f"{field_name} 不受支持；可用语言代码：{supported}")
    return normalized


def _contract_language(value: str, *, field_name: str) -> str:
    try:
        return normalize_language_code(value, field_name=field_name)
    except ValueError as exc:
        raise LanguageContractError("language_pair_invalid", str(exc)) from exc


def normalize_target_languages(
    *,
    source_lang: str,
    target_lang: str | None,
    target_langs: Sequence[str] | None,
) -> tuple[str, tuple[str, ...]]:
    normalized_source = normalize_language_code(source_lang, field_name="source_lang")
    normalized_primary = (
        normalize_language_code(target_lang, field_name="target_lang")
        if target_lang is not None
        else None
    )
    normalized_targets = tuple(
        normalize_language_code(item, field_name="target_langs")
        for item in (target_langs or ())
    )
    if len(normalized_targets) != len(set(normalized_targets)):
        raise ValueError("target_langs 不可包含重复语言")
    if not normalized_targets:
        normalized_targets = (normalized_primary or "en",)
    elif normalized_primary is not None and normalized_primary != normalized_targets[0]:
        raise ValueError("target_lang 必须与 target_langs 的第一项一致")
    primary = normalized_primary or normalized_targets[0]
    if normalized_source in normalized_targets:
        raise ValueError("目标语言不可与源语言相同")
    return primary, normalized_targets


def resolve_project_language_pair(
    *,
    project_source_lang: str,
    project_target_lang: str,
    project_target_langs: Sequence[str],
    source_lang: str | None,
    target_lang: str | None,
) -> tuple[str, str]:
    if (source_lang is None) != (target_lang is None):
        raise LanguageContractError(
            "language_pair_incomplete",
            "source_lang 与 target_lang 必须同时提供",
        )
    project_source = _contract_language(
        project_source_lang,
        field_name="project.source_lang",
    )
    allowed_targets = tuple(
        _contract_language(item, field_name="project.target_langs")
        for item in (project_target_langs or (project_target_lang,))
    )
    requested_source = (
        _contract_language(source_lang, field_name="source_lang")
        if source_lang is not None
        else project_source
    )
    requested_target = (
        _contract_language(target_lang, field_name="target_lang")
        if target_lang is not None
        else _contract_language(project_target_lang, field_name="project.target_lang")
    )
    if requested_source != project_source:
        raise LanguageContractError(
            "language_source_mismatch",
            "source_lang 与项目源语言不一致",
        )
    if requested_target not in allowed_targets:
        raise LanguageContractError(
            "language_target_not_configured",
            "target_lang 未包含在项目 target_langs 中",
        )
    return requested_source, requested_target


def resolve_optional_language_pair(
    source_lang: str | None,
    target_lang: str | None,
) -> tuple[str | None, str | None]:
    if source_lang is None and target_lang is None:
        return None, None
    if source_lang is None or target_lang is None:
        raise LanguageContractError(
            "language_pair_incomplete",
            "source_lang 与 target_lang 必须同时提供",
        )
    source = _contract_language(source_lang, field_name="source_lang")
    target = _contract_language(target_lang, field_name="target_lang")
    if source == target:
        raise LanguageContractError(
            "language_pair_invalid",
            "目标语言不可与源语言相同",
        )
    return source, target
