from io import BytesIO

import pandas as pd
import pytest

from app.utils.glossary_import import parse_pm_glossary


@pytest.mark.parametrize("text,encoding,filename", [
    ("原文,译文\n开始,Start\n", "utf-8-sig", "terms.csv"),
    ("source,target\n开始,Start\n", "utf-8", "terms.csv"),
    ("source,EN\n开始,Start\n", "utf-8", "terms.csv"),
    ("原文,en-US\n开始,Start\n", "utf-8", "terms.csv"),
    ("中文,英文\n开始,Start\n", "gb18030", "terms.csv"),
    ("术语汇总\n\n原文\t译文\n开始\tStart\n", "utf-16", "terms.tsv"),
    ("开始,Start\n", "utf-8", "terms.csv"),
    ("source (zh),target (en)\n开始,Start\n", "utf-8", "terms.csv"),
])
def test_common_pm_formats(text, encoding, filename):
    result = parse_pm_glossary(text.encode(encoding), filename, ["en", "ja"], default_target="en")
    assert result == [{"source": "开始", "translations": {"en": "Start"}}]


def test_excel_title_rows_multiple_sheets_and_notes_are_preserved():
    stream = BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame([["UI 术语表", None, None], ["原文", "英文", "备注"], ["开始", "Start", "按钮"]]).to_excel(writer, sheet_name="UI", header=False, index=False)
        pd.DataFrame([["物品", "Item"]]).to_excel(writer, sheet_name="Items", header=False, index=False)
    result = parse_pm_glossary(stream.getvalue(), "terms.xlsx", ["en"], default_target="en")
    assert result == [{"source": "开始", "translations": {"en": "Start"}, "notes": "按钮"}, {"source": "物品", "translations": {"en": "Item"}}]


@pytest.mark.parametrize("data", [
    "source,notes\n月,天体", "en,ja\nMoon,つき", "target,notes\nMoon,天体",
    "source,source,en\n月,日,Moon", "source,target\n月,Moon,Luna",
])
def test_invalid_header_cannot_be_misinterpreted_as_headerless_data(data):
    from app.errors import TerminologyError

    with pytest.raises(TerminologyError):
        parse_pm_glossary(data.encode(), "t.csv", ["en"], default_target="en")


def test_repeated_alternate_candidate_is_deduplicated_per_context():
    data = "source,en,category\n月,Moon,天体\n月,Luna,人名\n月,Luna,人名\n月,Luna,地名"
    parsed = parse_pm_glossary(data.encode(), "t.csv", ["en"])
    assert [(r["translations"]["en"], r["category"]) for r in parsed] == [
        ("Moon", "天体"), ("Luna", "人名"), ("Luna", "地名")
    ]


def test_complementary_language_rows_merge_only_when_unambiguous():
    data = "source,en,ja\n月,Moon,\n月,,つき\n空,Sky,\n空,Void,\n空,,そら"
    results = parse_pm_glossary(data.encode(), "pair.csv", ["en", "ja"])
    assert [entry["translations"] for entry in results] == [
        {"en": "Moon", "ja": "つき"}, {"en": "Sky"}, {"en": "Void"}, {"ja": "そら"}
    ]


def test_hidden_sheets_and_untranslated_only_file_cannot_replace_glossary():
    from app.errors import TerminologyError

    stream = BytesIO()
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        pd.DataFrame([["月", ""]], columns=["source", "en"]).to_excel(writer, sheet_name="Current", index=False)
        pd.DataFrame([["月", "Old"]], columns=["source", "en"]).to_excel(writer, sheet_name="Old", index=False)
        writer.book["Old"].sheet_state = "hidden"
    with pytest.raises(TerminologyError):
        parse_pm_glossary(stream.getvalue(), "terms.xlsx", ["en"])


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
def test_pm_invalid_control_character_cannot_enter_project(encoding):
    from app.errors import TerminologyError

    with pytest.raises(TerminologyError):
        parse_pm_glossary("source,en,notes\n月,Moon,n\x00ote".encode(encoding), "g.csv", ["en"])
