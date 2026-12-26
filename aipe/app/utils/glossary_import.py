"""Read ordinary PM spreadsheets without requiring a machine-specific header."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import pandas as pd

from app.errors import TerminologyError
from app.utils.text_utils import checked_text

LANGUAGES = {
    "zh": {"zh", "中文", "简体中文", "简中", "chinese", "cn"},
    "en": {"en", "英文", "英语", "english", "eng"},
    "ja": {"ja", "日文", "日语", "japanese", "jp"},
    "ko": {"ko", "韩文", "韩语", "korean", "kr"},
    "fr": {"fr", "法文", "法语", "french"},
    "de": {"de", "德文", "德语", "german"},
    "es": {"es", "西语", "西班牙语", "spanish"},
    "pt": {"pt", "葡语", "葡萄牙语", "portuguese"},
    "ru": {"ru", "俄语", "俄文", "russian"},
    "th": {"th", "泰语", "泰文", "thai"},
    "tr": {"tr", "土耳其语", "turkish"},
    "id": {"id", "印尼语", "印度尼西亚语", "indonesian"},
}
SOURCE = {"source", "original", "src", "sourcetext", "source原文", "原文source", "原文", "源文", "术语原文", "原词", "术语", "term"}
TARGET = {"target", "tgt", "targettext", "target译文", "译文target", "译文", "翻译", "translation", "对应译文"}
CATEGORY = {"category", "分类", "类型"}
NOTES = {"notes", "note", "备注", "说明", "注释"}


def clean(value) -> str:
    return "" if value is None or pd.isna(value) else checked_text(str(value)).strip().lstrip("\ufeff")


def header(value: str) -> str:
    return re.sub(r"[\s_（）()]", "", value).lower()


def column_role(value: str) -> str | None:
    """Honor explicit translation direction even when both language codes match."""
    label = header(value)
    if label in TARGET or label.startswith(("target", "译文", "translation")):
        return "target"
    if label in SOURCE or label.startswith(("source", "原文", "源文")):
        return "source"
    if label.endswith(("译文", "翻译")):
        return "target"
    if label.endswith("原文"):
        return "source"
    return None


def metadata_columns(names: list[str], aliases: dict) -> dict[str, int]:
    fields = {}
    for field, labels in aliases.items():
        indices = [i for i, label in enumerate(names) if label in labels]
        if len(indices) > 1:
            raise ValueError(f"有多个 {field} 列，无法确定应保留的语境")
        if indices:
            fields[field] = indices[0]
    return fields


def language(value: str) -> str | None:
    # Keep the locale boundary before header() removes underscores.
    value = header(value.replace("_", "-"))
    value = re.sub(r"^(?:source|target|原文|译文|源文)[:：/\-]?", "", value)
    for code, names in LANGUAGES.items():
        if value in names or value.startswith(code + "-") or value in {code + "us", code + "gb", code + "cn", code + "jp", code + "kr", code + "br"}:
            return code
        if any(value == name + suffix for name in names for suffix in ("翻译", "译文", "原文", "文本", "术语", "text")):
            return code
    return None


def visible_sheet_names(workbook: pd.ExcelFile) -> list[str]:
    """Tab order and visibility have different representations in openpyxl and xlrd."""
    if workbook.engine == "openpyxl":
        return [sheet.title for sheet in workbook.book.worksheets if sheet.sheet_state == "visible"]
    return [sheet.name for sheet in workbook.book.sheets() if sheet.visibility == 0]


def sheets(data: bytes, filename: str) -> dict[str, list[list[str]]]:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix in {".xlsx", ".xls", ".xlsm"}:
            with pd.ExcelFile(io.BytesIO(data)) as workbook:
                result = {}
                for name in visible_sheet_names(workbook):
                    frame = workbook.parse(name, header=None, dtype=str, keep_default_na=False)
                    result[name] = [[clean(v) for v in row] for row in frame.itertuples(index=False, name=None)]
                return result
        if suffix in {".csv", ".tsv", ".txt"}:
            text = None
            encodings = ["utf-16"] if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig", "gb18030"]
            for encoding in encodings:
                try:
                    text = data.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if text is None:
                raise TerminologyError("无法识别文本编码，请另存为 CSV UTF-8 或 Excel 后上传")
            # Titles may have fewer columns than the data. csv.reader accepts
            # ragged rows; pandas' inferred header/column count does not.
            lines = [line for line in text.splitlines()[:50] if any(d in line for d in ",\t;")]
            try:
                delimiter = csv.Sniffer().sniff("\n".join(lines), delimiters=",\t;").delimiter
            except csv.Error:
                delimiter = max(",\t;", key=lambda d: sum(line.count(d) for line in lines))
            return {"CSV": [[clean(v) for v in row] for row in csv.reader(io.StringIO(text), delimiter=delimiter, strict=True)]}
    except TerminologyError:
        raise
    except Exception as exc:
        raise TerminologyError(f"无法读取表格，请确认文件未加密、未损坏：{exc}") from exc
    raise TerminologyError("请上传 Excel、CSV 或 TSV 术语表")


def _cell(row: list[str], column: int) -> str:
    return row[column] if 0 <= column < len(row) else ""


def parse_pm_glossary(data: bytes, filename: str, allowed_targets, *, source_lang="zh", default_target=None) -> list[dict]:
    targets = list(allowed_targets)
    fallback = default_target or (targets[0] if len(targets) == 1 else None)
    entries: list[dict] = []
    seen: set[tuple] = set()
    for name, raw in sheets(data, filename).items():
        rows = [(i + 1, row) for i, row in enumerate(raw) if sum(bool(v) for v in row) >= 2]
        if not rows:
            continue
        source_col = None
        target_cols: dict[str, int] = {}
        meta: dict[str, int] = {}
        start = 0
        for index, (_, row) in enumerate(rows[:50]):
            names = [header(v) for v in row]
            languages = [language(cell) for cell in row]
            roles = [column_role(name) for name in names]
            sources = [i for i, v in enumerate(names) if v in SOURCE]
            if not sources:
                sources = [i for i, code in enumerate(languages) if code == source_lang and roles[i] != "target"]
            if len(sources) > 1:
                raise TerminologyError(f"工作表「{name}」有多个原文列")
            if not sources:
                if any(roles) or sum(map(bool, languages)) >= 2:
                    raise TerminologyError(f"工作表「{name}」缺少 {source_lang} 原文列")
                continue
            src = sources[0]
            dest = {}
            for i, code in enumerate(languages):
                if i == src or code not in targets or roles[i] == "source":
                    continue
                if code in dest:
                    raise TerminologyError(f"工作表「{name}」有多个 {code} 译文列，请拆成多行或多表")
                dest[code] = i
            generic = [i for i, label in enumerate(names) if label in TARGET]
            if generic:
                if len(generic) > 1 or not fallback or fallback in dest:
                    raise TerminologyError(f"工作表「{name}」的译文列重复或语种不明确，请标明每列语种")
                dest[fallback] = generic[0]
            if dest:
                source_col, target_cols, start = src, dest, index + 1
                try:
                    meta = metadata_columns(names, {"category": CATEGORY, "notes": NOTES})
                except ValueError as exc:
                    raise TerminologyError(f"工作表「{name}」：{exc}") from exc
                break
            raise TerminologyError(f"工作表「{name}」缺少对应的译文列，项目目标语言为 {', '.join(targets)}")
        if source_col is None:
            if not fallback:
                raise TerminologyError("这是未标明语言的双列表，请先选择对应工作语种再上传")
            source_col, target_cols = 0, {fallback: 1}
            if [header(v) for v in rows[0][1][:2]] == ["a", "b"]:
                start = 1
        data_start = rows[start - 1][0] if start else rows[0][0] - 1
        width = len(raw[data_start - 1]) if start else len(rows[0][1])
        for number, row in enumerate(raw[data_start:], data_start + 1):
            if any(row[width:]):
                raise TerminologyError(f"工作表「{name}」第 {number} 行超出表头列数")
            source = _cell(row, source_col)
            if not source:
                continue
            translations = {code: text for code, col in target_cols.items() if (text := _cell(row, col))}
            item = {"source": source, "translations": translations}
            item.update({field: text for field, col in meta.items() if (text := _cell(row, col))})
            key = (source, tuple(sorted(translations.items())), item.get("category"), item.get("notes"))
            if key not in seen:
                seen.add(key)
                entries.append(item)
    if not any(item["translations"] for item in entries):
        raise TerminologyError("没有找到术语数据，请确认至少有原文和译文两列")

    # Merge complementary language columns only if the entire sense has one
    # translation per language. Never attach a third-language name to an
    # arbitrary candidate when a sense has competing translations.
    by_sense: dict[tuple, dict[str, str]] = {}
    ambiguous = set()
    for item in entries:
        key = (item["source"], item.get("category"), item.get("notes"))
        merged = by_sense.setdefault(key, {})
        for code, value in item["translations"].items():
            if merged.setdefault(code, value) != value:
                ambiguous.add(key)
    output = []
    for item in entries:
        key = (item["source"], item.get("category"), item.get("notes"))
        if key in ambiguous:
            output.append(item)
        elif key in by_sense:
            output.append({**item, "translations": by_sense.pop(key)})
    return output
