"""文件解析工具测试：待译文本上传解析，含 content_type 列提取。"""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest
from openpyxl import Workbook

from app.errors import TerminologyError
from app.utils.file_parser import (
    CorpusParseError,
    parse_corpus_bytes,
    parse_terminology_bytes,
    parse_text_bytes,
)


class TestParseTextBytes:
    """parse_text_bytes 返回 ``[{source, content_type}, ...]`` 的测试。"""

    def test_txt_no_content_type(self):
        data = "你好\n世界\n".encode()
        result = parse_text_bytes(data, "test.txt")
        assert result == [
            {"source": "你好", "content_type": None},
            {"source": "世界", "content_type": None},
        ]

    def test_csv_with_content_type_column(self):
        df = pd.DataFrame(
            {
                "中文": ["少侠", "恭桶"],
                "文本类型": ["UI文本", "道具"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "test.csv")
        assert result == [
            {"source": "少侠", "content_type": "UI文本"},
            {"source": "恭桶", "content_type": "道具"},
        ]

    def test_csv_with_type_alias(self):
        """content_type 列支持别名：类型 / type / category 等。"""
        df = pd.DataFrame(
            {
                "source": ["a", "b"],
                "category": ["剧情", "UI文本"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "test.csv")
        assert result == [
            {"source": "a", "content_type": "剧情"},
            {"source": "b", "content_type": "UI文本"},
        ]

    def test_csv_no_content_type_column(self):
        """没有 content_type 列时，所有 content_type 为 None。"""
        df = pd.DataFrame({"source": ["a", "b"]})
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "test.csv")
        assert result == [
            {"source": "a", "content_type": None},
            {"source": "b", "content_type": None},
        ]

    def test_xlsx_with_content_type(self):
        df = pd.DataFrame(
            {
                "中文": ["活动A", "活动B"],
                "类型": ["通知弹窗", "任务"],
            }
        )
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        result = parse_text_bytes(buf.getvalue(), "test.xlsx")
        assert result == [
            {"source": "活动A", "content_type": "通知弹窗"},
            {"source": "活动B", "content_type": "任务"},
        ]

    def test_json_string_array(self):
        data = b'["a", "b"]'
        result = parse_text_bytes(data, "test.json")
        assert result == [
            {"source": "a", "content_type": None},
            {"source": "b", "content_type": None},
        ]

    def test_json_object_array_with_content_type(self):
        data = '[{"source": "a", "content_type": "UI文本"}, {"source": "b", "type": "剧情"}]'.encode()
        result = parse_text_bytes(data, "test.json")
        assert result == [
            {"source": "a", "content_type": "UI文本"},
            {"source": "b", "content_type": "剧情"},
        ]

    def test_json_object_array_no_type(self):
        data = b'[{"source": "a"}, {"src": "b"}]'
        result = parse_text_bytes(data, "test.json")
        assert result == [
            {"source": "a", "content_type": None},
            {"source": "b", "content_type": None},
        ]

    def test_empty_rows_skipped(self):
        df = pd.DataFrame(
            {
                "source": ["a", None, "", "b"],
                "类型": ["UI", None, "", "剧情"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "test.csv")
        assert result == [
            {"source": "a", "content_type": "UI"},
            {"source": "b", "content_type": "剧情"},
        ]


class TestParseDialogColumns:
    """xlsx/csv 同时携带 id/说话人/time 列时，应附加 dialog_id / speaker / time 字段。"""

    def test_xlsx_with_dialog_columns(self):
        df = pd.DataFrame(
            {
                "id": ["23600058", "23600058", "23600058"],
                "说话人": ["若萍", "玩家", "若萍"],
                "time": [None, 5.0, 11.0],
                "原文": ["这……这是我那本册子！", "栀婷可是出了什么事？", "当年她出宫时……"],
                "content_type": ["剧情", "剧情", "剧情"],
            }
        )
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        result = parse_text_bytes(buf.getvalue(), "对话.xlsx")
        assert len(result) == 3
        assert result[0] == {
            "source": "这……这是我那本册子！",
            "content_type": "剧情",
            "dialog_id": "23600058",
            "speaker": "若萍",
            "time": None,
        }
        assert result[1]["time"] == 5.0
        assert result[1]["speaker"] == "玩家"
        assert result[2]["time"] == 11.0

    def test_csv_without_dialog_columns_unchanged(self):
        """无 dialog 列时返回结构保持向后兼容，不带 dialog_id/speaker/time。"""
        df = pd.DataFrame({"source": ["a", "b"], "类型": ["UI", "剧情"]})
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "test.csv")
        for entry in result:
            assert "dialog_id" not in entry
            assert "speaker" not in entry
            assert "time" not in entry

    def test_content_type_does_not_steal_speaker_column(self):
        """`name` 同时在 speaker 别名和 (无) content_type 中：speaker 应取走它，
        content_type 不该误读说话人名字。"""
        df = pd.DataFrame(
            {
                "id": ["1", "1"],
                "name": ["甲", "乙"],
                "原文": ["你好", "再见"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "t.csv")
        assert result[0]["speaker"] == "甲"
        assert result[0]["content_type"] is None
        assert result[1]["speaker"] == "乙"

    def test_time_unparseable_becomes_none(self):
        df = pd.DataFrame(
            {
                "id": ["x", "x"],
                "说话人": ["A", "B"],
                "time": ["abc", "3.5"],
                "原文": ["s1", "s2"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "t.csv")
        assert result[0]["time"] is None
        assert result[1]["time"] == 3.5

    def test_json_object_array_with_dialog_fields(self):
        data = (
            '[{"source": "你好", "id": "x1", "speaker": "甲", "time": 1.0},'
            ' {"source": "再见", "id": "x1", "speaker": "乙", "time": 2.5}]'
        ).encode()
        result = parse_text_bytes(data, "test.json")
        assert result == [
            {
                "source": "你好",
                "content_type": None,
                "dialog_id": "x1",
                "speaker": "甲",
                "time": 1.0,
            },
            {
                "source": "再见",
                "content_type": None,
                "dialog_id": "x1",
                "speaker": "乙",
                "time": 2.5,
            },
        ]

    def test_csv_preserves_expanded_dialog_context_columns(self):
        df = pd.DataFrame(
            {
                "id": ["scene-1", "scene-1"],
                "角色信息 无需本地化": ["奥黛丽", "阿尔杰"],
                "受话人": ["阿尔杰", "奥黛丽"],
                "场景ID": ["chapter34", "chapter34"],
                "关系阶段": ["founding_period", "founding_period"],
                "场景语气": ["guarded", "guarded"],
                "参考信息": ["交易开始", "交付配方"],
                "原文": ["我已经带来了。", "这是配方。"],
            }
        )
        buf = io.StringIO()
        df.to_csv(buf, index=False)

        result = parse_text_bytes(buf.getvalue().encode("utf-8"), "dialog.csv")

        assert result[0] == {
            "source": "我已经带来了。",
            "content_type": None,
            "dialog_id": "scene-1",
            "speaker": "奥黛丽",
            "addressee": "阿尔杰",
            "scene_id": "chapter34",
            "relationship_stage": "founding_period",
            "scene_tone": "guarded",
            "context_note": "交易开始",
        }

    def test_json_addressee_list_is_normalized_for_entity_matching(self):
        data = json.dumps(
            [
                {
                    "source": "诸位，请听我说。",
                    "id": "scene-1",
                    "speaker": "克莱恩",
                    "addressee_ids": ["奥黛丽", "阿尔杰"],
                    "scene_id": "chapter34",
                }
            ],
            ensure_ascii=False,
        ).encode("utf-8")

        result = parse_text_bytes(data, "dialog.json")

        assert result[0]["addressee"] == "奥黛丽 | 阿尔杰"
        assert result[0]["scene_id"] == "chapter34"


def test_project_workbook_layout_selects_sheet_ranges_and_dialog_metadata():
    cover = pd.DataFrame([["说明页"], ["不要作为待译文本"]])
    trial = pd.DataFrame([[None] * 4 for _ in range(10)])
    trial.iat[3, 0] = "灵界裂隙"
    trial.iat[3, 2] = "玩法"
    trial.iat[5, 0] = "奥黛丽"
    trial.iat[5, 1] = "下午好，愚者先生。"
    trial.iat[5, 2] = "塔罗会交易开始"
    trial.iat[6, 0] = "阿尔杰"
    trial.iat[6, 1] = "这是配方。"
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        cover.to_excel(writer, sheet_name="说明", header=False, index=False)
        trial.to_excel(writer, sheet_name="试译", header=False, index=False)

    content_scope = {
        "workbook_layout": {
            "sheet": "试译",
            "sections": [
                {
                    "id": "functional",
                    "row_start": 4,
                    "row_end": 4,
                    "source_column": "A",
                    "content_type_column": "C",
                    "context_note_column": "C",
                },
                {
                    "id": "dialogue",
                    "row_start": 6,
                    "row_end": 7,
                    "source_column": "B",
                    "speaker_column": "A",
                    "context_note_column": "C",
                    "content_type": "剧情",
                    "dialog_id": "scene.demo",
                    "scene_id": "scene.demo",
                    "relationship_stage": "early",
                    "scene_tone": "guarded",
                    "use_row_as_time": True,
                },
            ],
        }
    }

    result = parse_text_bytes(
        buf.getvalue(),
        "trial.xlsx",
        content_scope=content_scope,
    )

    assert result == [
        {
            "source": "灵界裂隙",
            "content_type": "玩法",
            "context_note": "玩法",
        },
        {
            "source": "下午好，愚者先生。",
            "content_type": "剧情",
            "dialog_id": "scene.demo",
            "speaker": "奥黛丽",
            "scene_id": "scene.demo",
            "relationship_stage": "early",
            "scene_tone": "guarded",
            "context_note": "塔罗会交易开始",
            "time": 6.0,
        },
        {
            "source": "这是配方。",
            "content_type": "剧情",
            "dialog_id": "scene.demo",
            "speaker": "阿尔杰",
            "scene_id": "scene.demo",
            "relationship_stage": "early",
            "scene_tone": "guarded",
            "context_note": None,
            "time": 7.0,
        },
    ]

@pytest.mark.parametrize("invalid", [False, True])
def test_all_visible_translation_sheets_or_named_error(invalid):
    book = Workbook()
    book.active.append(["index", "source", "target"])
    book.active.append([1, "First line", ""])
    second = book.create_sheet("Dialogue")
    second.append([None, None])
    second.append(["tr", "wrong" if invalid else "en"])
    second.append(["unrelated", "Second line"])
    book.active = second
    book.create_sheet("Empty")
    hidden = book.create_sheet("Internal")
    hidden.sheet_state = "hidden"
    hidden.append(["source"])
    hidden.append(["Private"])
    stream = io.BytesIO()
    book.save(stream)
    if invalid:
        with pytest.raises(ValueError, match="Dialogue"):
            parse_text_bytes(stream.getvalue(), "demo.xlsx", source_lang="en")
    else:
        items = parse_text_bytes(stream.getvalue(), "demo.xlsx", source_lang="en")
        assert [item["source"] for item in items] == ["First line", "Second line"]


def _translation_table(rows, ext):
    if ext == "json":
        return json.dumps(rows, ensure_ascii=False).encode()
    df = pd.DataFrame(rows)
    if ext == "csv":
        return df.to_csv(index=False).encode()
    buf = io.BytesIO()
    df.to_excel(buf, index=False)
    return buf.getvalue()


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
@pytest.mark.parametrize(("lang", "label"), [("ja", "日语"), ("en", "en_US"), ("de", "de-DE")])
def test_language_column_not_first_or_always_chinese(ext, lang, label):
    data = _translation_table([{"id": "0007", "中文": "另一种语言", label: "original"}], ext)
    result = parse_text_bytes(data, f"translation.{ext}", source_lang=lang)
    assert result == [{"source": "original", "content_type": None, "dialog_id": "0007"}]


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
def test_canonical_translation_fields_win_over_aliases(ext):
    row = {
        "zh": "旧原文", "source": "新原文", "dialog_id": "scene", "id": "300",
        "speaker": "甲", "name": "演员", "category": "UI", "content_type": "剧情",
        "time": 4, "t": 0, "context_note": "new", "参考信息": "old",
    }
    for values in (row, dict(reversed(row.items()))):
        data = _translation_table([values], ext)
        assert parse_text_bytes(data, f"translation.{ext}") == [{
            "source": "新原文", "dialog_id": "scene", "speaker": "甲",
            "time": 4, "context_note": "new", "content_type": "剧情",
        }]


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
def test_missing_requested_source_does_not_translate_ids_or_another_language(ext):
    data = _translation_table([{"id": 35, "en": "Old translation"}], ext)
    with pytest.raises(ValueError, match="原文"):
        parse_text_bytes(data, f"translation.{ext}", source_lang="zh")


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
def test_indonesian_source_is_not_its_own_dialog_id(ext):
    data = _translation_table([{"id": "Halo", "zh": "你好"}], ext)
    assert parse_text_bytes(data, f"translation.{ext}", source_lang="id") == [
        {"source": "Halo", "content_type": None}
    ]


def test_xlsx_speaker_alias_with_spaces_survives_header_normalization():
    raw = _translation_table([{"source": "早", "角色信息 无需本地化": "甲"}], "xlsx")
    assert parse_text_bytes(raw, "dialog.xlsx")[0]["speaker"] == "甲"


@pytest.mark.parametrize("time", ["NaN", "inf", "-Infinity"])
def test_nonfinite_file_times_are_not_sort_keys(time):
    data = f"source,time\nhi,{time}".encode()
    assert parse_text_bytes(data, "dialog.csv")[0]["time"] is None


@pytest.mark.parametrize("data", [
    b"source,content_type\nhello,world,UI",
    b"source,source\nhello,world",
])
def test_misaligned_translation_columns_are_rejected(data):
    with pytest.raises(ValueError):
        parse_text_bytes(data, "dialog.csv")


@pytest.mark.parametrize("invalid", [32, {"source": ["Hello"]}, {"source": {"text": "Hello"}}])
def test_json_translation_file_fails_with_row_number_instead_of_partial_import(invalid):
    with pytest.raises(ValueError, match="2"):
        parse_text_bytes(json.dumps(["good", invalid]).encode(), "input.json")


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
@pytest.mark.parametrize(("src", "tgt", "expected"), [
    ("ja", "en", ("月です", "Moon")),
    ("en", "zh", ("Moon", "月")),
    ("zh", "ja", ("月", "月です")),
])
def test_corpus_uses_requested_pair_in_any_column_order(ext, src, tgt, expected):
    row = {"id": "007", "ja": "月です", "zh": "月", "en": "Moon", "status": "Approved", "context": "sky"}
    data = _translation_table([row], ext)
    rows = parse_corpus_bytes(data, f"corpus.{ext}", source_lang=src, target_lang=tgt)
    assert rows == [{"source": expected[0], "target": expected[1], "status": "Approved", "context": "sky"}]


@pytest.mark.parametrize("ext", ["csv", "xlsx", "json"])
def test_wrong_pair_rejected_before_corpus_replacement(ext):
    data = _translation_table([{"source": "月", "英文": "Moon"}], ext)
    with pytest.raises(CorpusParseError):
        parse_corpus_bytes(data, f"corpus.{ext}", source_lang="zh", target_lang="ja")


@pytest.mark.parametrize("parse,exception", [(parse_terminology_bytes, TerminologyError), (parse_corpus_bytes, CorpusParseError)])
@pytest.mark.parametrize("raw", [
    "id,source\n42,月", "source,notes\n月,天空", "target,category\nMoon,天体",
    "source,target,target\n月,Moon,Luna", "source,target\n月,Moon,Luna",
])
def test_missing_or_shifted_pair_columns_cannot_create_fake_translations(parse, exception, raw):
    with pytest.raises(exception):
        parse(raw.encode(), "data.csv")


def test_corpus_visible_sheets_are_read_in_order_without_hidden_drafts():
    book = Workbook()
    book.active.append(["source", "target"])
    book.active.append(["月", "Moon"])
    book.create_sheet("Story").append(["target", "source"])
    book["Story"].append(["Sun", "日"])
    draft = book.create_sheet("Draft")
    draft.sheet_state = "hidden"
    draft.append(["source", "target"])
    draft.append(["星", "Star"])
    stream = io.BytesIO()
    book.save(stream)
    assert parse_corpus_bytes(stream.getvalue(), "data.xlsx") == [
        {"source": "月", "target": "Moon"}, {"source": "日", "target": "Sun"}
    ]
    assert [(t["source"], t["target"]) for t in parse_terminology_bytes(stream.getvalue(), "data.xlsx")] == [
        ("月", "Moon"), ("日", "Sun")
    ]


@pytest.mark.parametrize(("filename", "payload"), [
    ("input.csv", b"source\nfirst\x00missing\n"),
    ("input.txt", b"text\x00after"),
    ("input.json", b'[{"source":"first", "source":"last"}]'),
    ("input.json", b'[{"source":"abc", "speaker":{"a":"b"}}]'),
    ("input.json", b'[{"source":"abc", "addressee_ids":[{}, "ok"]}]'),
    ("input.json", b'[{"source":"abc", "context_note":true}]'),
    ("input.json", b'[{"source":"abc", "protected_tokens":["", "a"]}]'),
    ("input.json", b'[{"source":"abc", "protected_tokens":["a", 1]}]'),
    ("input.json", b'[{"source":"abc", "protected_tokens":"oops"}]'),
    ("input.csv", b"source,protected_tokens\nabc,oops\n"),
    ("input.json", b'[{"source":1e400}]'),
    ("input.json", br'["\ud800"]'),
    ("input.json", br'[{"source":"text\u0000after"}]'),
])
def test_reject_corrupt_or_lossy_input(filename, payload):
    with pytest.raises(ValueError):
        parse_text_bytes(payload, filename)


@pytest.mark.parametrize("payload", [
    b'[{"source":"A", "target":"first", "target":"last"}]',
    br'[{"source":"A", "target":"\udfff"}]',
    b'[{"source":"A", "target":NaN}]',
    b'[{"source":1e309, "target":"B"}]',
])
def test_reject_corrupt_corpus_json(payload):
    with pytest.raises(CorpusParseError):
        parse_corpus_bytes(payload, "input.json")


def test_excel_explicit_protected_tokens():
    stream = io.BytesIO()
    pd.DataFrame({"source": ["<x>hi", "foo"], "protected_tokens": ['["<x>"]', ""]}).to_excel(stream, index=False)
    rows = parse_text_bytes(stream.getvalue(), "dialog.xlsx")
    assert [row["protected_tokens"] for row in rows] == [["<x>"], []]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
@pytest.mark.parametrize(("parse", "error"), [
    (parse_terminology_bytes, TerminologyError), (parse_corpus_bytes, CorpusParseError),
])
def test_paired_upload_checks_decoded_text_not_encoding_bytes(parse, error, encoding):
    good = "source,target\n月,Moon"
    assert parse(good.encode(encoding), "data.csv") == [{"source": "月", "target": "Moon"}]
    with pytest.raises(error):
        parse((good + "\x00hidden").encode(encoding), "data.csv")


def test_xls_import_never_uses_hidden_first_sheet_or_omits_visible_tabs(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    sheets = [SimpleNamespace(name="draft", visibility=1), SimpleNamespace(name="cover", visibility=2),
              SimpleNamespace(name="first", visibility=0), SimpleNamespace(name="second", visibility=0)]

    def frame(name, **kwargs):
        return pd.DataFrame([["source"], [name]])

    workbook = SimpleNamespace(engine="xlrd", book=SimpleNamespace(sheets=lambda: sheets), parse=frame)
    monkeypatch.setattr(pd, "ExcelFile", lambda *args, **kwargs: nullcontext(workbook))
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: frame("draft"))
    assert [row["source"] for row in parse_text_bytes(b"workbook", "rows.xls")] == ["first", "second"]


@pytest.mark.parametrize("ext", ["xlsx", "csv", "json"])
def test_dialogue_clock_cells_sort_by_seconds_and_fraction(ext):
    from datetime import time

    values = [
        {"source": "late", "time": time(1, 0, 1, 125000) if ext == "xlsx" else "01:00:01.125"},
        {"source": "early", "time": "0:01:02"},
        {"source": "mid", "time": "00:01:02,250"},
        {"source": "bad", "time": "00:61:02"},
        {"source": "numeric", "time": "4.5"},
    ]
    data = _translation_table(values, ext)
    items = parse_text_bytes(data, f"clock.{ext}")
    assert [row["time"] for row in items] == [3601.125, 62, 62.25, None, 4.5]


def _profile_sample(layout, protected='["@@HERO"]'):
    book = Workbook()
    book.active.append(["source", "markers", "time"])
    book.active.append(["Hello @@HERO", protected, "00:00:03.500"])
    stream = io.BytesIO()
    book.save(stream)
    return parse_text_bytes(stream.getvalue(), "demo.xlsx", content_scope={"workbook_layout": layout})


@pytest.mark.parametrize("protected", ['["@@HERO"]', 'null', '[""]'])
def test_project_layout_honors_protected_token_columns(protected):
    layout = {"sheet": "Sheet", "sections": [{
        "row_start": 2, "row_end": 100, "source_column": "A", "protected_tokens_column": "B", "time_column": "C",
    }]}
    if protected != '["@@HERO"]':
        with pytest.raises(ValueError, match="protected_tokens"):
            _profile_sample(layout, protected)
    else:
        rows = _profile_sample(layout, protected)
        assert rows == [{"source": "Hello @@HERO", "content_type": None, "protected_tokens": ["@@HERO"], "time": 3.5}]


@pytest.mark.parametrize("invalid", [
    "A", [], {"sheet": "Sheet", "sections": [{"row_start": True, "source_column": "A"}]},
    {"sheet": "Sheet", "sections": [{"row_start": 2.8, "source_column": "A"}]},
    {"sheet": "Sheet", "sections": [{"row_start": 2, "source_column": "Z"}]},
    {"sheet": "Sheet", "sections": [{"row_start": 2, "source_column": "A", "protected_tokens_column": "Z"}]},
])
def test_project_layout_must_not_select_the_wrong_rows_or_drop_a_named_column(invalid):
    with pytest.raises(ValueError):
        _profile_sample(invalid)


@pytest.mark.parametrize("headers", [
    "target_zh,source_en", "译文:zh,原文:en", "target(zh),en", "zh,source(en)",
])
def test_language_prefixed_columns_never_reverse_an_explicit_translation_direction(headers):
    from app.utils.glossary_import import parse_pm_glossary

    data = f"{headers}\n月,Moon".encode()
    with pytest.raises(TerminologyError):
        parse_terminology_bytes(data, "words.csv", source_lang="zh", target_lang="en")
    with pytest.raises(CorpusParseError):
        parse_corpus_bytes(data, "words.csv", source_lang="zh", target_lang="en")
    with pytest.raises(TerminologyError):
        parse_pm_glossary(data, "words.csv", ["en"], source_lang="zh")


@pytest.mark.parametrize("header", ["target_zh", "译文(zh)", "target", "translation", "译文：zh"])
def test_target_only_file_never_falls_back_to_translating_its_first_column(header):
    data = f"{header},other\nWrong,ignored".encode()
    with pytest.raises(ValueError, match="原文"):
        parse_text_bytes(data, "targets.csv", source_lang="zh")


@pytest.mark.parametrize("src,dst", [
    ("de_DE", "fr_FR"), ("ru_RU", "th_TH"), ("pt_PT", "es_ES"), ("tr_TR", "id_ID"),
    ("zh_CN", "ja_JP"), ("ko_KR", "en_GB"),
])
def test_standard_locale_headers_keep_the_right_direction_across_all_ingestion_paths(src, dst):
    from app.utils.glossary_import import parse_pm_glossary

    a, b = src[:2], dst[:2]
    data = f"Notes,target ({dst}),source ({src})\ncontext,target value,source value".encode()
    assert parse_text_bytes(data, "words.csv", source_lang=a)[0]["source"] == "source value"
    for parse in (parse_terminology_bytes, parse_corpus_bytes):
        result = parse(data, "file.csv", source_lang=a, target_lang=b)
        assert [(row["source"], row["target"]) for row in result] == [("source value", "target value")]
    assert parse_pm_glossary(data, "words.csv", [b], source_lang=a) == [
        {"source": "source value", "translations": {b: "target value"}, "notes": "context"}
    ]


@pytest.mark.parametrize("labels", ["category,category", "notes,notes", "category,分类"])
def test_glossary_context_headers_cannot_silently_overwrite_one_another(labels):
    from app.utils.glossary_import import parse_pm_glossary

    raw = f"source,en,{labels}\n空,Void,奖池,天空".encode()
    with pytest.raises(TerminologyError):
        parse_terminology_bytes(raw, "t.csv")
    with pytest.raises(TerminologyError):
        parse_pm_glossary(raw, "t.csv", ["en"])
