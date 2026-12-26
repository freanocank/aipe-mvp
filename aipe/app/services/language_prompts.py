from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from app.services.languages import LanguageContractError, normalize_language_code


def prompt_line(value: str) -> str:
    """Keep an input cell within one physical prompt line."""
    if any(c in value for c in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
        return (json.dumps(value, ensure_ascii=False).replace("\x85", "\\u0085")
                .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))
    return value


LANGUAGE_PROMPT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "en": (
        "Use idiomatic English and preserve concise game-UI phrasing.",
        "Apply natural English punctuation, capitalization, articles, and number agreement.",
    ),
    "ja": (
        "Use natural Japanese word order; omit pronouns when Japanese normally does so.",
        "Keep terminology, full-width punctuation, counters, and politeness level consistent.",
    ),
    "ko": (
        "Use natural Korean spacing, particles, and sentence endings.",
        "Keep honorific level and character voice consistent across connected lines.",
    ),
    "de": (
        "Apply correct German case, gender, number, verb position, and compound nouns.",
        "Keep the configured form of address consistent and avoid source-language syntax.",
    ),
    "fr": (
        "Apply French gender/number agreement, contractions, and natural typography.",
        "Keep the configured form of address and register consistent.",
    ),
    "ru": (
        "Apply correct Russian case, gender, number, aspect, and verb agreement.",
        "Resolve grammatical gender from context; flag genuine ambiguity in the reason.",
    ),
    "es": (
        "Use idiomatic Spanish for the configured locale and consistent forms of address.",
        "Apply natural punctuation, agreement, and UI brevity.",
    ),
    "pt": (
        "Use idiomatic Portuguese for the configured locale and avoid mixing regional variants.",
        "Apply natural contractions, agreement, and forms of address.",
    ),
    "tr": (
        "Respect Turkish agglutination, vowel harmony, case suffixes, and natural word order.",
        "Attach suffixes to placeholders or proper nouns in a grammatically valid way.",
    ),
    "th": (
        "Produce natural Thai rather than word-for-word output; use Thai spacing conventions.",
        "Keep classifiers, particles, pronouns, and politeness appropriate to context.",
    ),
    "id": (
        "Use natural Indonesian affixes, pronouns, and register.",
        "Avoid unnecessary literal calques and keep UI text concise.",
    ),
}

DEFAULT_LANGUAGE_PREFERENCES: dict[str, dict[str, str]] = {
    "en": {"register": "neutral", "locale": "en-US"},
    "ja": {"register": "neutral", "politeness": "auto"},
    "ko": {"register": "neutral", "speech_level": "polite"},
    "de": {"register": "neutral", "address_form": "Sie"},
    "fr": {"register": "neutral", "address_form": "vous"},
    "ru": {"register": "neutral"},
    "es": {"register": "neutral", "locale": "es-419"},
    "pt": {"register": "neutral", "locale": "pt-BR"},
    "tr": {"register": "neutral"},
    "th": {"register": "neutral"},
    "id": {"register": "neutral"},
}

_ALLOWED: dict[str, dict[str, set[str]]] = {
    code: {"register": {"neutral", "formal", "casual"}}
    for code in LANGUAGE_PROMPT_TEMPLATES
}
_ALLOWED["en"]["locale"] = {"en-US", "en-GB"}
_ALLOWED["es"]["locale"] = {"es-419", "es-ES"}
_ALLOWED["pt"]["locale"] = {"pt-BR", "pt-PT"}
_ALLOWED["ja"]["politeness"] = {"auto", "desu_masu", "plain"}
_ALLOWED["ko"]["speech_level"] = {"polite", "formal", "plain"}
_ALLOWED["de"]["address_form"] = {"Sie", "du"}
_ALLOWED["fr"]["address_form"] = {"vous", "tu"}


def normalize_language_preferences(
    raw: Mapping[str, Any] | None,
    target_langs: Sequence[str],
) -> dict[str, dict[str, str]]:
    targets = tuple(
        normalize_language_code(code, field_name="target_langs")
        for code in target_langs
    )
    provided = {} if raw is None else raw
    if not isinstance(provided, Mapping):
        raise LanguageContractError("invalid_language_preferences", "language_preferences 必须是按目标语言组织的对象")
    unknown_targets = set(provided) - set(targets)
    if unknown_targets:
        raise ValueError(
            "language_preferences 包含未配置的目标语言："
            + ", ".join(sorted(unknown_targets))
        )

    normalized: dict[str, dict[str, str]] = {}
    for code in targets:
        defaults = dict(DEFAULT_LANGUAGE_PREFERENCES.get(code, {"register": "neutral"}))
        values = provided.get(code, {})
        if not isinstance(values, Mapping):
            raise LanguageContractError("invalid_language_preferences", f"language_preferences.{code} 必须是对象")
        allowed = _ALLOWED.get(code, {"register": {"neutral", "formal", "casual"}})
        unknown_keys = set(values) - set(allowed)
        if unknown_keys:
            raise ValueError(
                f"language_preferences.{code} 包含不支持的字段："
                + ", ".join(sorted(unknown_keys))
            )
        for key, value in values.items():
            if not isinstance(value, str) or value not in allowed[key]:
                choices = ", ".join(sorted(allowed[key]))
                raise ValueError(
                    f"language_preferences.{code}.{key} 不受支持；可用值：{choices}"
                )
            defaults[key] = value
        normalized[code] = defaults
    return normalized


def language_preference_section(
    target_lang: str,
    preferences: Mapping[str, Mapping[str, str]] | None,
) -> str:
    code = normalize_language_code(target_lang, field_name="target_lang")
    if code not in LANGUAGE_PROMPT_TEMPLATES:
        return ""
    effective = dict(DEFAULT_LANGUAGE_PREFERENCES.get(code, {"register": "neutral"}))
    if preferences and code in preferences:
        effective.update(preferences[code])
    preference_lines = [f"- {key}: {value}" for key, value in effective.items()]
    return "\n".join(["## Project language preferences", *preference_lines])


def language_default_rules_section(target_lang: str) -> str:
    code = normalize_language_code(target_lang, field_name="target_lang")
    rules = LANGUAGE_PROMPT_TEMPLATES.get(code)
    if not rules:
        return ""
    return "\n".join(
        [f"## {code.upper()} target-language rules", *(f"- {rule}" for rule in rules)]
    )


def language_prompt_section(
    target_lang: str,
    preferences: Mapping[str, Mapping[str, str]] | None,
) -> str:
    """Compatibility helper using the canonical preference -> default-rule order."""
    return "\n\n".join(
        section
        for section in (
            language_preference_section(target_lang, preferences),
            language_default_rules_section(target_lang),
        )
        if section
    )
