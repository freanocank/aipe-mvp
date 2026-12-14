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
