"""Parse and normalize structured LLM translation output."""

from __future__ import annotations

import json
import re

from app.errors import TranslationError
from app.schemas.web_search import WebSearchResult

_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\s*[.\)）。、:：]\s*(.+?)\s*$")


def parse_single_llm_output(raw: str) -> tuple[str, str | None]:
    """Extract a single translation and optional reason from an LLM response."""
    text = raw.strip()
    result = _extract_translation_reason(text)
    if result is None:
        # 仍允许纯文本（包括游戏变量），但不能把损坏的响应对象当作译文。
        if re.search(r'"(?:translation|reason)"\s*:', text):
            raise TranslationError("模型返回的译文结构不完整")
        result = (text, None)
    if not result[0]:
        raise TranslationError("模型返回了空译文")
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
    for line in raw.splitlines():
        match = _NUMBERED_LINE_RE.match(line)
        if not match:
            continue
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


def valid_translation(translation: str | None, protected_tokens: list[str] | None) -> bool:
    """Compare literal tokens in occurrence order, including repetitions and shared prefixes."""
    if not isinstance(translation, str) or not translation.strip():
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


def _extract_translation_reason(text: str) -> tuple[str, str | None] | None:
    """Recover wrapped JSON and malformed strings without truncating quoted text."""
    start = text.find("{")
    if start >= 0:
        try:
            data, _ = json.JSONDecoder(strict=False).raw_decode(text, start)
            if isinstance(data, dict):
                # 允许纯文本中嵌入位置占位符，如 "Received {} items"。
                if not data and text != "{}" and not text.startswith("```"):
                    return None
                translation = data.get("translation")
                if not isinstance(translation, str):
                    raise TranslationError("模型返回的 translation 缺失或不是字符串")
                return translation.strip(), str(data.get("reason") or "").strip() or None
        except (json.JSONDecodeError, ValueError):
            pass

    fields = re.search(
        r'"translation"\s*:\s*"(.*)"\s*,\s*"reason"\s*:\s*"(.*)"\s*\}',
        text,
        re.DOTALL,
    )
    if fields:
        return _decode_field(fields.group(1)), _decode_field(fields.group(2)) or None
    translation = re.search(r'"translation"\s*:\s*"(.*)"\s*\}', text, re.DOTALL)
    return (_decode_field(translation.group(1)), None) if translation else None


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
    "valid_translation",
]
