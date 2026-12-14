"""Read ordinary PM spreadsheets without requiring a machine-specific header."""
from __future__ import annotations

import csv
import io
import re
from pathlib import Path

import pandas as pd

from app.errors import TerminologyError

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
SOURCE = {"source", "src", "sourcetext", "source原文", "原文source", "原文", "源文", "术语原文", "原词", "术语", "term"}
TARGET = {"target", "tgt", "targettext", "target译文", "译文target", "译文", "翻译", "translation", "对应译文"}
CATEGORY = {"category", "分类", "类型"}
NOTES = {"notes", "note", "备注", "说明", "注释"}


def clean(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip().lstrip("\ufeff")


def header(value: str) -> str:
    return re.sub(r"[\s_（）()]", "", value).lower()


def language(value: str) -> str | None:
    value = header(value)
    value = re.sub(r"^(?:source|target|原文|译文|源文)[:：/\-]?", "", value)
    for code, names in LANGUAGES.items():
        if value in names or value.startswith(code + "-") or value in {code + "us", code + "gb", code + "cn", code + "jp", code + "kr", code + "br"}:
            return code
        if any(value == name + suffix for name in names for suffix in ("翻译", "译文", "原文", "文本", "术语", "text")):
            return code
    return None


def sheets(data: bytes, filename: str) -> dict[str, list[list[str]]]:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix in {".xlsx", ".xls", ".xlsm"}:
            frames = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=str, keep_default_na=False)
            return {name: [[clean(v) for v in row] for row in frame.values.tolist()] for name, frame in frames.items()}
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
            return {"CSV": [[clean(v) for v in row] for row in csv.reader(io.StringIO(text), delimiter=delimiter)]}
    except TerminologyError:
        raise
    except Exception as exc:
        raise TerminologyError(f"无法读取表格，请确认文件未加密、未损坏：{exc}") from exc
    raise TerminologyError("请上传 Excel、CSV 或 TSV 术语表")


def parse_pm_glossary(data: bytes, filename: str, allowed_targets, *, source_lang="zh", default_target=None) -> list[dict]:
    targets = list(allowed_targets)
    fallback = default_target or (targets[0] if len(targets) == 1 else None)
    entries: list[dict] = []
    seen: dict[str, dict] = {}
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
            src = next((i for i, v in enumerate(names) if v in SOURCE), None)
            if src is None:
                src = next((i for i, v in enumerate(names) if language(v) == source_lang), None)
            dest = {code: i for i, v in enumerate(names) if (code := language(v)) in targets and i != src}
            generic = next((i for i, v in enumerate(names) if v in TARGET), None)
            if src is not None and generic is not None and not dest and fallback:
                dest = {fallback: generic}
            if src is not None and dest:
                source_col, target_cols, start = src, dest, index + 1
                meta = {"category": next((i for i, v in enumerate(names) if v in CATEGORY), -1), "notes": next((i for i, v in enumerate(names) if v in NOTES), -1)}
                break
            if src is not None and (generic is not None or any(language(v) for v in names)):
                raise TerminologyError(f"工作表「{name}」的目标语言与项目不匹配或不明确；项目目标语言为 {', '.join(targets)}。双列表请选择对应工作语种后上传")
        if source_col is None:
            if not fallback:
                raise TerminologyError("这是未标明语言的双列表，请先选择对应工作语种再上传")
            source_col, target_cols = 0, {fallback: 1}
            if [header(v) for v in rows[0][1][:2]] == ["a", "b"]:
                start = 1
        data_start = rows[start - 1][0] if start else rows[0][0] - 1
        for line, row in enumerate(raw[data_start:], data_start + 1):
            value = lambda col: row[col] if 0 <= col < len(row) else ""
            source = value(source_col)
            if not source:
                continue
            translations = {code: value(col) for code, col in target_cols.items() if value(col)}
            item = {"source": source, "translations": translations}
            item.update({field: value(col) for field, col in meta.items() if value(col)})
            previous = seen.get(source.casefold())
            if previous:
                conflicts = [code for code, text in translations.items() if previous["translations"].get(code) not in (None, text)]
                if conflicts or any(item.get(field) != previous.get(field) for field in ("category", "notes")):
                    entries.append(item)
                    continue
                previous["translations"].update(translations)
                for field in ("category", "notes"):
                    if item.get(field) and item[field] != previous.get(field):
                        previous[field] = "；".join(filter(None, [previous.get(field), item[field]]))
                continue
            seen[source.casefold()] = item
            entries.append(item)
    if not entries:
        raise TerminologyError("没有找到术语数据，请确认至少有原文和译文两列")
    return entries
