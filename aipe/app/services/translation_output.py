"""Parse and normalize structured LLM translation output."""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache

import regex

from app.errors import TranslationError
from app.schemas.web_search import WebSearchResult
from app.utils.text_utils import PRINTF_PATTERN

_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\s*[.\)）。、:：]\s*(.+?)\s*$")


_FENCED = re.compile(r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)


def _unwrap_fence(raw: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise TranslationError("模型未返回有效文本")
    text = raw.strip()
    if text.startswith("```"):
        match = _FENCED.fullmatch(text)
        if not match:
            raise TranslationError("模型返回的代码块不完整")
        return match[1].strip()
    return text


def parse_single_llm_output(raw: str) -> tuple[str, str | None]:
    """Accept a single response object or a legacy plain-text translation."""
    text = _unwrap_fence(raw)
    result = _extract_translation_reason(text)
    if result is None:
        if (
            re.search(r'"(?:translation|reason)"\s*:', text)
            or re.match(r'\{\s*"', text)
            or raw.strip().lower().startswith("```json")
        ):
            raise TranslationError("模型返回的译文结构不完整")
        result = (text, None)
    if not result[0]:
        raise TranslationError("模型返回了空译文")
    try:
        for field in result:
            if field:
                if "\x00" in field:
                    raise TranslationError("模型返回了无效空字符")
                field.encode()
    except UnicodeEncodeError as exc:
        raise TranslationError("模型返回了无效 Unicode 字符") from exc
    return result


def parse_numbered_output_positional(
    raw: str, expected: int, *, times: list[float | None] | None = None
) -> list[tuple[str, str | None]] | None:
    """兼容旧对话入口。只有能与输入一一对应的时间码可以替代行号。"""
    return parse_numbered_output(raw, expected, times=times)


def parse_numbered_output(
    raw: str, expected: int, *, times: list[float | None] | None = None
) -> list[tuple[str, str | None]] | None:
    """按 1..N 或完整的对话时间码集合对齐，拒绝重复、缺号和未知编号。"""
    if not raw or expected <= 0:
        return None
    found: dict[int, tuple[str, str | None]] = {}
    try:
        lines = _unwrap_fence(raw).splitlines()
    except TranslationError:
        return None
    for line in lines:
        if not line.strip():
            continue
        match = _NUMBERED_LINE_RE.match(line)
        if not match:
            # A continuation or a second response cannot safely be assigned.
            return None
        try:
            index = int(match.group(1))
            if index in found or len(found) >= expected:
                return None
            found[index] = parse_single_llm_output(match.group(2))
        except (TranslationError, ValueError):
            return None
    if len(found) != expected:
        return None
    if set(found) == set(range(1, expected + 1)):
        return [found[index] for index in range(1, expected + 1)]
    if times is not None and len(times) == expected and set(times) == set(found):
        return [found[int(t)] for t in times if t is not None]
    return None


# A dynamic format like {value:{width}.{precision}f} is one field. Matching
# only its inner variables loses the outer argument and its type specifier.
_NESTED_FIELD = r"\{[^{}:\n]*:[^{}\n]*(?:\{[^{}\n]*\}[^{}\n]*)+\}"
_AUTO_FIELD = re.compile(r"\{(?=[}:!.\[])")
_MARKER = re.compile(
    r"#[A-Fa-f0-9]{6}(?:[A-Fa-f0-9]{2})?(?![A-Fa-f0-9])|#[A-Z]|"
    r"\$\{[^{}\n]+\}|\{\{[^{}\n]*\}\}|" + _NESTED_FIELD + r"|\{[^{}\n]*\}|</?[A-Za-z][^>\n]*>|%%|" + PRINTF_PATTERN
)
_COLOR_OPEN = {"#G", "#C", "#H", "#R", "#Y"}


_TAG_MATCH_TIMEOUT = 0.05


@lru_cache(maxsize=256)
def _tag_patterns(rules: tuple[str, ...]) -> tuple[regex.Pattern, ...]:
    return tuple(regex.compile(rule, regex.VERSION0) for rule in rules)


def _project_markers(text: str, rules: tuple[str, ...]) -> Counter[str]:
    """Apply the project patterns independently, counting overlapping rules only once per span."""
    try:
        spans = {
            match.span()
            for pattern in _tag_patterns(rules)
            for match in pattern.finditer(text, timeout=_TAG_MATCH_TIMEOUT)
            if match.end() != match.start()
        }
    except (TimeoutError, regex.error, RecursionError, OverflowError) as exc:
        raise TranslationError("项目 Tag 规则无效或匹配超时，请检查规则") from exc
    return Counter(text[start:end] for start, end in sorted(spans))


def required_markers(source: str, tag_rules: tuple[str, ...] = ()) -> Counter[str]:
    """Use one definition for the prompt, TM hits, generated output and saved results."""
    counts = Counter(_MARKER.findall(source))
    if tag_rules:
        counts |= _project_markers(source, tag_rules)
    return counts


def _color_order_valid(colors: list[str]) -> bool:
    depth = 0
    for color in colors:
        depth += -1 if color == "#E" else 1
        if depth < 0:
            return False
    return depth == 0


_TAG = re.compile(r"<(/?)([A-Za-z][\w:.-]*)[^>\n]*>")


def _balanced_tags(tags: list[re.Match[str]]) -> bool:
    # Ignore standalone markers such as <br> and <sprite=1>.
    paired = {tag[2] for tag in tags if tag[1]}
    stack = []
    for tag in tags:
        if tag[1]:
            if not stack or stack.pop() != tag[2]:
                return False
        elif tag[2] in paired and not tag[0].endswith("/>"):
            stack.append(tag[2])
    return not stack


def _markers_valid(source: str, translation: str) -> bool:
    original_tokens = _MARKER.findall(source)
    translated_tokens = _MARKER.findall(translation)
    if original_tokens == translated_tokens:
        return True
    if Counter(original_tokens) != Counter(translated_tokens):
        return False
    # Named and numbered arguments may move. Anonymous ones consume values in order.
    def positional(tokens):
        # The two formatting conventions consume independent argument lists.
        percent = [t for t in tokens if t.startswith("%") and not t.startswith(("%%", "%(")) and "$" not in t]
        braces = [t for t in tokens if t.startswith("{") and not t.startswith("{{") and _AUTO_FIELD.search(t)]
        return percent, braces

    if positional(original_tokens) != positional(translated_tokens):
        return False
    if "#E" in original_tokens:
        colors = _COLOR_OPEN | {"#E"}
        before = [t for t in original_tokens if t in colors]
        after = [t for t in translated_tokens if t in colors]
        if before != after and not (_color_order_valid(before) and _color_order_valid(after)):
            return False
    if "</" not in source:
        return True
    original = list(_TAG.finditer(source))
    translated = list(_TAG.finditer(translation))
    if _balanced_tags(original):
        return _balanced_tags(translated)
    # A string may be a fragment of markup continued on a different line.
    return [tag[0] for tag in original] == [tag[0] for tag in translated]


def valid_translation(
    translation: str | None, protected_tokens: list[str] | None, *, source: str, tag_rules: tuple[str, ...] = ()
) -> bool:
    """Compare literal tokens in occurrence order, including repetitions and shared prefixes."""
    if not isinstance(translation, str) or not translation.strip() or "\x00" in translation:
        return False
    if not _markers_valid(source, translation):
        return False
    if tag_rules:
        try:
            if _project_markers(source, tag_rules) != _project_markers(translation, tag_rules):
                return False
        except TranslationError:
            return False
    if not protected_tokens:
        return True
    if not all(protected_tokens):
        return False
    tokens = sorted(set(protected_tokens), key=len, reverse=True)
    pattern = "|".join(map(re.escape, tokens))
    return re.findall(pattern, translation) == protected_tokens


def extract_image_analysis(web_refs: list[WebSearchResult] | None) -> str | None:
    """Return the first non-empty image analysis from web references."""
    if not web_refs:
        return None
    return next((ref.image_analysis for ref in web_refs if ref.image_analysis), None)


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise TranslationError("模型返回重复的 JSON 字段")
    return data


def _extract_translation_reason(text: str) -> tuple[str, str | None] | None:
    """Preserve literal game variables while rejecting ambiguous model responses."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        data, end = json.JSONDecoder(strict=False, object_pairs_hook=_unique_fields).raw_decode(text, start)
    except json.JSONDecodeError:
        # Some providers omit escaping around quoted dialogue. Limit recovery to
        # one complete object with only the standard fields, never multiple rows.
        if re.findall(r'(?<!\\)"([\w-]+)"\s*:', text) not in (["translation"], ["translation", "reason"]):
            return None
        fields = re.fullmatch(
            r'\{\s*"translation"\s*:\s*"(.*?)"(?:\s*,\s*"reason"\s*:\s*"(.*)")?\s*\}',
            text, re.DOTALL,
        )
        if fields:
            return _decode_field(fields[1]), _decode_field(fields[2] or "") or None
        return None
    except (ValueError, RecursionError) as exc:
        raise TranslationError("模型返回的 JSON 无效") from exc
    if not data and text != "{}":
        # Legacy plain output such as "Received {} items".
        return None
    if text[:start].strip() not in ("", "\ufeff") or text[end:].strip():
        raise TranslationError("应只返回一条译文")
    translation = data.get("translation")
    reason = data.get("reason")
    if not isinstance(translation, str):
        raise TranslationError("模型返回的 translation 缺失或不是字符串")
    if reason is not None and not isinstance(reason, str):
        raise TranslationError("模型返回的 reason 不是字符串")
    return translation.strip(), (reason or "").strip() or None


def _decode_field(value: str) -> str:
    try:
        return json.loads('"' + value + '"', strict=False).strip()
    except (json.JSONDecodeError, ValueError):
        return re.sub(
            r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})',
            lambda match: json.loads('"' + match.group(0) + '"'),
            value,
        ).strip()


__all__ = [
    "extract_image_analysis",
    "parse_numbered_output",
    "parse_numbered_output_positional",
    "parse_single_llm_output",
    "required_markers",
    "valid_translation",
]
