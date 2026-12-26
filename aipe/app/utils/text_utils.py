"""文本处理工具。"""

import json
import math
import re

# A number followed by "%" and a word is usually a discount or a stat.
# Apply the check only at the type letter, after dynamic widths and lengths,
# so even "2%lld" and "%dHP" still carry a real format argument.
PRINTF_PATTERN = (
    r"%(?:\d+\$|\([\w.-]+\))?[-+#']*(?:\d+|\*(?:\d+\$)?)?"
    r"(?:\.(?:\d+|\*(?:\d+\$)?)?)?(?:hh|ll|[hlzjtL])?"
    r"(?!(?<=\d%)[a-zA-Z]{2})(?:[sdifuxX@]|[oacAEFeGgp](?![a-zA-Z]))"
)


def chunk(items: list, size: int) -> list[list]:
    if size <= 0:
        raise ValueError("size must be > 0")
    return [items[i : i + size] for i in range(0, len(items), size)]


def checked_text(value: str) -> str:
    """Accept only strings that can round-trip through UTF-8 files and CSV."""
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError("必须为不含空字符的文本")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise ValueError("文本编码无效") from exc
    return value


def parse_tag_rules(value: object) -> tuple[str, ...]:
    """Validate the portable regex subset used by both editor and API."""
    if not isinstance(value, list) or not 1 <= len(value) <= 20:
        raise ValueError("tag_rules 必须是包含 1 至 20 条规则的数组")
    rules: list[str] = []
    for rule in value:
        if not isinstance(rule, str) or not rule or len(rule) > 500:
            raise ValueError("Tag 正则不能为空且长度不能超过 500 个字符")
        if (
            "(?P" in rule or "\\k<" in rule or "(?#" in rule or "(?>" in rule
            or "(?(" in rule or re.search(r"\(\?[aiLmsux-]", rule) or re.search(r"\\[AZ]", rule)
        ):
            raise ValueError(f"Tag 正则 {rule!r} 使用了前后端不兼容的语法")
        try:
            pattern = re.compile(checked_text(rule))
        except (re.error, ValueError, OverflowError, RecursionError) as exc:
            raise ValueError(f"无效 Tag 正则 {rule!r}: {exc}") from exc
        if pattern.search("") is not None:
            raise ValueError(f"Tag 正则 {rule!r} 不可匹配空字符串")
        rules.append(rule)
    return tuple(rules)


def read_strict_json(text: str | bytes):
    """Refuse lossy key overwrites and values that cannot round-trip to storage."""
    def unique_object(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("JSON 对象含重复字段")
        return fields

    def check(value):
        if isinstance(value, dict):
            for key, child in value.items():
                check(key)
                check(child)
        elif isinstance(value, list):
            for child in value:
                check(child)
        elif isinstance(value, str):
            checked_text(value)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("JSON 含非有限数字")

    try:
        data = json.loads(text, object_pairs_hook=unique_object)
        check(data)
        return data
    except (RecursionError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("JSON 格式或编码无效") from exc
