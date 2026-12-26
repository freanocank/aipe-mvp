import json
import unittest

import pytest

from app.errors import TranslationError
from app.services.translation_output import (
    parse_numbered_output,
    parse_single_llm_output,
    valid_translation,
)


class TranslationOutputTests(unittest.TestCase):
    def test_fenced_json_keeps_quotes_tags_and_newlines(self):
        translation = 'Known as "#YDarkened Brow#E".\nOnly Lone Cloud can help.'
        payload = json.dumps({"translation": translation, "reason": "保留段落及标签"}, ensure_ascii=False)
        self.assertEqual(parse_single_llm_output("```json\n" + payload + "\n```"), (translation, "保留段落及标签"))

    def test_literal_newline_in_json_does_not_truncate_escaped_quote(self):
        raw = '{"translation": "First line.\nCalled \\"Shield\\" in combat.", "reason": "保留引号"}'
        self.assertEqual(parse_single_llm_output(raw), ('First line.\nCalled "Shield" in combat.', "保留引号"))

    def test_malformed_unescaped_quotes_keep_remainder(self):
        raw = '{"translation": "Use "Shield" now.\\nThen retreat.", "reason": "技能名为 "Shield""}'
        self.assertEqual(parse_single_llm_output(raw), ('Use "Shield" now.\nThen retreat.', '技能名为 "Shield"'))

    def test_numbered_rows_decode_escaped_content(self):
        raw = '1. {"translation": "Use \\"#YShield#E\\".", "reason": "技能"}\n2. Plain text'
        self.assertEqual(parse_numbered_output(raw, 2), [('Use "#YShield#E".', "技能"), ("Plain text", None)])

    def test_plain_text_is_preserved(self):
        self.assertEqual(parse_single_llm_output('Use {skill_name}.'), ('Use {skill_name}.', None))

    def test_unnamed_placeholders_preserved(self):
        text = "Received {} items."
        self.assertEqual(parse_single_llm_output(text), (text, None))

    def test_numbered_rows_reordered_only_when_indexes_are_unique(self):
        expected = [("A", None), ("B", None)]
        self.assertEqual(parse_numbered_output("2. B\n1. A", 2), expected)
        self.assertIsNone(parse_numbered_output("1. A\n1. Wrong\n2. B", 2))


@pytest.mark.parametrize("raw", [
    '{"translation":"Hello"} {"translation":"Goodbye"}',
    '{"translation":"Hello","translation":"Goodbye"}',
    '{"translation":"Hello","reason":"OK","reason":"wrong"}',
    '[{"translation":"Hi"},{"translation":"Bye"}]',
    '{"translation":"OK"}\n{"translation":',
    '{"translation":"OK"}\n2. wrong second row',
    '{"translation":"Hello","reason":{"other":1}}',
    '{"translation":"Hello", "reason": "truncated"',
    '{"translation": "A", "reason": "ok", "translation": "B"}',
    '{"translation":"\\ud800"}',
    ' ```json\n{"translation":"ok"}',
    '```json\nnull\n```',
    None,
])
def test_single_output_rejects_ambiguous_or_unusable_payloads(raw):
    with pytest.raises(TranslationError):
        parse_single_llm_output(raw)


@pytest.mark.parametrize("raw", [
    "1. Hi\npart of first translation\n2. Bye",
    "1. Hi\n2.\n2. Bye",
    '1. {"translation":"A"} {"translation":"B"}\n2. Bye',
    '1. Hello\n2. Bye\n{"translation":"unassigned"}',
    "1. Hello\n2. Bye\n3.",
])
def test_numbered_output_never_drops_unassigned_rows(raw):
    assert parse_numbered_output(raw, 2) is None


def test_numbered_output_keeps_escaped_newlines_and_optional_outer_fence():
    raw = '```json\n2. End\n1. {"translation":"First\\nSecond"}\n```'
    assert parse_numbered_output(raw, 2) == [("First\nSecond", None), ("End", None)]


@pytest.mark.parametrize(("source", "target"), [
    ("#Y金币#E", "#EGold#Y"),
    ("剩余 %02d 秒", "Seconds remaining"),
    ("奖励 %.2f", "Reward: %f"),
    ("耗时 %1$.2f", "Elapsed"),
    ("总数 %d / %s", "Total %s / %d"),
    ("加载完成", "Loaded {n}"),
    ("你好", "<b>Hello</b>"),
    ("颜色 #E6A327", "Color #E6FFFF"),
])
def test_generated_markers_cannot_be_dropped_reversed_or_invented(source, target):
    assert not valid_translation(target, None, source=source)


@pytest.mark.parametrize(("source", "target"), [
    ("#Y金额#E：%.2f", "Amount #Y%.2f#E"),
    ("#G甲#E 和 #Y乙#E", "#YB#E and #GA#E"),
    ("总共 %1$02d 和 %2$s", "%2$s and %1$02d in total"),
    ("赢得 {n} 次", "Win {n} times"),
    ("#E6A327 金币", "Gold #E6A327"),
    ("今天有折扣", "50% discount today"),
])
def test_reordering_markers_and_translating_ordinary_punctuation(source, target):
    assert valid_translation(target, None, source=source)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("raw", [r'{"translation":"A\u0000B"}', r'{"translation":"clean","reason":"a\u0000b"}', "a\x00b"])
def test_null_bytes_from_provider_cannot_poison_saved_json_or_csv(raw):
    with pytest.raises(TranslationError):
        parse_single_llm_output(raw)
    assert not valid_translation("a\x00b", None, source="AB")


@pytest.mark.parametrize("marker", [
    "%@", "%1$@", "%c", "%o", "%.2e", "%g", "%.*f", "%*.*f", "%lld", "%zu", "%p",
    "%(player)s", "{{name}}",
])
def test_runtime_format_specifiers_cannot_disappear_or_change(marker):
    source = f"得分 {marker}"
    assert not valid_translation("Score", None, source=source)
    assert valid_translation(f"Score {marker}", None, source=source)
    if marker == "{{name}}":
        assert not valid_translation("Score {name}", None, source=source)


@pytest.mark.parametrize("source,translated,valid", [
    ("给 %@ 加 %d 分", "Add %d points to %@", False),
    ("给 %1$@ 加 %2$d 分", "Add %2$d points to %1$@", True),
    ("%s (%.*f)", "%.*f (%s)", False),
    ("%(player)s 得到 %(count)d", "%(count)d for %(player)s", True),
    ("限时优惠 50%off", "50% de réduction", True),
    ("概率 80% chance", "80% probability", True),
])
def test_positional_and_named_format_arguments_keep_their_own_semantics(source, translated, valid):
    assert valid_translation(translated, None, source=source) == valid


@pytest.mark.parametrize("prefix", ["Hello\n2. ", "1. Hello 2. ", "A sentence. ", "null\n", "{}\n"])
def test_single_response_cannot_discard_a_previous_plain_translation(prefix):
    with pytest.raises(TranslationError):
        parse_single_llm_output(prefix + '{"translation":"Goodbye"}')


def test_numbered_output_does_not_replace_a_line_with_embedded_json():
    assert parse_numbered_output('1. Hello 2. {"translation":"Goodbye"}\n2. End', 2) is None
    assert parse_numbered_output('1. {"translation":"Hello"}\n2. End', 2) == [("Hello", None), ("End", None)]


@pytest.mark.parametrize(("source", "translation"), [
    ("{} 体力 {:.1f}", "Stamina {:.1f} for {}"),
    ("{!r} 数量 {:d}", "Count {:d} of {!r}"),
    ("{[name]} 分数 {:04d}", "Score {:04d} for {[name]}"),
    ("{.name} 机率 {:.0%}", "Chance {:.0%} for {.name}"),
    ("{:{}} 秒 {}", "Seconds {} {:{}}"),
])
def test_implicit_brace_arguments_cannot_be_reordered(source, translation):
    assert not valid_translation(translation, None, source=source)
    assert valid_translation(source, None, source=source)


@pytest.mark.parametrize(("source", "translation"), [
    ("{score:.{precision}f}", "{level:.{precision}f}"),
    ("{value:{width}.{precision}f}", "{width}-{precision}"),
    ("{0:{1}.{2}f}", "{0:{1}.{2}g}"),
    ("{value:{width}}", "{width}"),
    ("{user.score!s:>{width}}", "{user.age!s:>{width}}"),
])
def test_nested_format_spec_keeps_the_complete_field_in_prompt_and_output(source, translation):
    from app.services.translation_output import required_markers

    assert not valid_translation(translation, None, source=source)
    assert required_markers(source)[source] == 1
    template = "{total:d} " + source
    assert valid_translation(source + " {total:d}", None, source=template)


def test_independent_explicit_and_implicit_fields_remain_movable():
    assert valid_translation("{1:.1f} for {0}", None, source="{0} 体力 {1:.1f}")
    assert valid_translation("{score:.1f} for {name}", None, source="{name} 体力 {score:.1f}")
    assert valid_translation("{{item}} {}", None, source="{} {{item}}")
    assert valid_translation("%d {}", None, source="{} %d")


@pytest.mark.parametrize("suffix", ["discount", "increase", "success", "faster", "unused", "xp"])
def test_percentage_words_are_not_abbreviated_printf_fields(suffix):
    from app.services.project_service import DEFAULT_TAG_RULES
    from app.services.translation_output import required_markers

    source = f"50%{suffix}"
    for rules in ((), DEFAULT_TAG_RULES):
        assert not required_markers(source, rules)
        assert valid_translation("50% bonus", None, source=source, tag_rules=rules)
        assert not valid_translation("HP", None, source="%dHP", tag_rules=rules)
        assert not valid_translation("Time", None, source="%s后", tag_rules=rules)
        assert not valid_translation("Level 2", None, source="Level 2%lld", tag_rules=rules)


@pytest.mark.parametrize("source,target,marker", [
    ("你好 ${user}", "Hello {user}", "${user}"),
    ("任务 ${player.name}", "Task {player.name}", "${player.name}"),
    ("你好 {user}", "Hello ${user}", "{user}"),
])
def test_dollar_interpolation_keeps_its_own_syntax(source, target, marker):
    from app.services.project_service import DEFAULT_TAG_RULES
    from app.services.translation_output import required_markers

    for rules in ((), DEFAULT_TAG_RULES):
        assert required_markers(source, rules) == {marker: 1}
        assert not valid_translation(target, None, source=source, tag_rules=rules)
        assert valid_translation("Hello " + marker, None, source=source, tag_rules=rules)
