"""文件解析工具：术语表 / 双语语料 / 文本输入。

术语表支持 .xlsx / .xls / .csv，按所选语言对或 source/target 表头识别列。
可选 category / notes，工作簿默认按顺序读取可见工作表。
"""

from __future__ import annotations

import io
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

from app.config import get_settings
from app.errors import StyleGuideError, TerminologyError
from app.utils import glossary_import
from app.utils.glossary_import import language as header_language
from app.utils.text_utils import read_strict_json

_TARGET_ALIASES = {"英语", "英文", "译文", "target", "tgt", "en", "english"}
# Explicit schema names take precedence over legacy aliases in every file format.
_TEXT_COLUMNS = {
    "content_type": ("content_type", "文本类型", "类型", "type", "category", "分类"),
    "protected_tokens": ("protected_tokens", "受保护变量", "保护标记"),
    "dialog_id": ("dialog_id", "dialogue_id", "对话id", "对话编号", "id"),
    "speaker": (
        "speaker", "说话人", "speaker_id", "角色", "角色信息_无需本地化",
        "character", "actor", "name",
    ),
    "time": ("time", "时间", "时刻", "timestamp", "t"),
    "addressee": ("addressee", "addressee_id", "addressee_ids", "受话人", "对话对象"),
    "scene_id": ("scene_id", "场景id", "场景编号"),
    "relationship_stage": ("relationship_stage", "关系阶段"),
    "scene_tone": ("scene_tone", "场景语气", "情绪语气"),
    "context_note": ("context_note", "上下文备注", "语境备注", "参考信息"),
}


_TERM_FIELDS = {
    "category": ("category", "分类", "类型"),
    "notes": ("notes", "note", "备注", "说明", "注释"),
}
_CORPUS_FIELDS = {
    "context": ("context", "上下文", "场景", "scene", "note", "备注"),
    "status": ("status", "审校状态", "reviewstatus", "状态", "state", "级别"),
}


def _protected_tokens(value) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        value = read_strict_json(value)
    if not isinstance(value, list) or any(not isinstance(t, str) or not t.strip() for t in value):
        raise ValueError("protected_tokens 必须是由非空字符串组成的数组")
    return value


def _paired_columns(
    headers: Iterable,
    source_lang: str,
    target_lang: str,
    extras: dict[str, tuple[str, ...]],
    *,
    positional: bool,
) -> dict[str, int]:
    """Never fill a missing half of a named pair with an arbitrary column."""
    raw_headers = [_clean(v) for v in headers]
    names = [glossary_import.header(v) for v in raw_headers]
    langs = [header_language(v) for v in raw_headers]
    roles = [glossary_import.column_role(name) for name in names]

    def select(aliases: set[str], code: str, role: str) -> int | None:
        indices = [i for i, name in enumerate(names) if name in aliases]
        if not indices:
            indices = [i for i, lang in enumerate(langs) if lang == code and roles[i] in (None, role)]
        if len(indices) > 1:
            raise ValueError(f"有多个 {code} 列，无法确定语言对")
        return indices[0] if indices else None

    src = select(glossary_import.SOURCE, source_lang, 'source')
    tgt = select(glossary_import.TARGET, target_lang, 'target')
    if src is None and tgt is None:
        # Compatibility for historical two-column files with custom headings.
        metadata = {v for group in (_TERM_FIELDS, _CORPUS_FIELDS) for aliases in group.values() for v in aliases}
        if positional and len(names) >= 2 and not any(langs) and not any(roles) and not metadata.intersection(names[:2]):
            src, tgt = 0, 1
        elif not any(langs):
            return {}
    if src is None or tgt is None or src == tgt:
        raise ValueError(f"缺少 {source_lang} 原文或 {target_lang} 译文列，请核对文件语言对")
    return {"source": src, "target": tgt, **glossary_import.metadata_columns(names, extras)}


def _paired_row(row: list | tuple, fields: dict[str, int]) -> dict[str, str] | None:
    values = {}
    for field, index in fields.items():
        if index >= len(row):
            continue
        value = row[index]
        if isinstance(value, (list, dict, bool)):
            raise TypeError(f"{field} 必须是文本或数字")
        if cleaned := _clean(value):
            values[field] = cleaned
    return values if "source" in values and "target" in values else None


def _paired_tables(
    data: bytes, filename: str, *, source_lang: str | None, target_lang: str | None,
    terminology: bool,
) -> list[dict]:
    source, target = source_lang or "zh", target_lang or "en"
    sheets = glossary_import.sheets(data, filename)
    multiple = len(sheets) > 1
    entries = []
    seen: set[tuple] = set()
    for name, rows in sheets.items():
        populated = ((i, row) for i, row in enumerate(rows, 1) if any(row))
        first = next(populated, None)
        if first is None:
            continue
        _, headings = first
        try:
            fields = _paired_columns(
                headings, source, target, _TERM_FIELDS if terminology else _CORPUS_FIELDS,
                positional=not multiple,
            )
        except ValueError as exc:
            raise ValueError(f"工作表「{name}」：{exc}") from exc
        if not fields:
            if multiple and sum(bool(cell) for cell in headings) < 2:
                continue  # cover/instruction sheets
            raise ValueError(f"工作表「{name}」缺少原文和译文列")
        for number, row in populated:
            if any(row[len(headings):]):
                raise ValueError(f"工作表「{name}」第 {number} 行超出表头列数")
            entry = _paired_row(row, fields)
            if not entry:
                continue
            if terminology:
                if multiple:
                    entry.setdefault("category", name.strip())
                key = tuple(entry.items())
                if key in seen:
                    continue
                seen.add(key)
            entries.append(entry)
    return entries


def parse_terminology_file(
    path: str | Path, *, source_lang: str | None = None, target_lang: str | None = None,
) -> list[dict]:
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise TerminologyError(f"无法读取术语表: {p}") from exc
    return parse_terminology_bytes(data, p.name, source_lang=source_lang, target_lang=target_lang)


def parse_terminology_bytes(
    data: bytes, filename: str, *, source_lang: str | None = None, target_lang: str | None = None,
) -> list[dict]:
    """Keep unique source/target/context variants across visible workbook sheets."""
    if Path(filename).suffix.lower() not in {".xlsx", ".xls", ".csv"}:
        raise TerminologyError("不支持的术语表格式（仅支持 .xlsx/.xls/.csv）")
    try:
        return _paired_tables(
            data, filename, source_lang=source_lang, target_lang=target_lang, terminology=True,
        )
    except (ValueError, TypeError) as exc:
        raise TerminologyError(f"术语表解析失败: {exc}") from exc


def _clean(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def parse_multilingual_terminology_bytes(data: bytes, filename: str, allowed_targets: Iterable[str], *, source_lang: str = "zh", default_target: str | None = None) -> list[dict]:
    from app.utils.glossary_import import parse_pm_glossary
    return parse_pm_glossary(data, filename, allowed_targets, source_lang=source_lang, default_target=default_target)


# ---------- XML helpers（docx / TMX 等 ZIP+XML 格式共用） ----------

_XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"
# TMX inline codes（bpt/ept/ph 等）：自身没有文本时回退到 equiv-text，保证原始标记不丢失。
_INLINE_EQUIV_TAGS = frozenset(
    {"ph", "pc", "x", "bx", "ex", "bpt", "ept", "it", "g", "mrk", "sub"}
)
_XML_DOCTYPE_MARKERS = (b"<!DOCTYPE", b"<!ENTITY")


def _local_name(tag) -> str:
    """返回去除 XML 命名空间后的元素名。"""
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _contains_xml_doctype(raw: bytes) -> bool:
    """检测 DOCTYPE / 实体声明，UTF-16、UTF-32 写法同样拦截。

    expat 会展开内部实体，因此恶意 XML 必须在进入解析器前拒绝；外部实体
    （XXE）也永不解析。
    """
    flat = raw.replace(b"\x00", b"")
    return any(marker in flat for marker in _XML_DOCTYPE_MARKERS)


def _inline_text(element) -> str:
    """按文档顺序拼接元素文本；空的内联标记回退为 ``equiv-text``。"""
    chunks: list[str] = []
    if element.text:
        chunks.append(element.text)
    for child in element:
        chunks.append(_inline_text(child))
        if child.tail:
            chunks.append(child.tail)
    text = "".join(chunks)
    if not text and _local_name(element.tag) in _INLINE_EQUIV_TAGS:
        return element.get("equiv-text") or ""
    return text


# ---------- 风格指南 ----------

_STYLE_GUIDE_SUFFIXES = {".txt", ".md", ".markdown", ".docx"}

# docx 是 ZIP + XML：解压规模与正文读取都必须有界，避免恶意文件耗尽内存。
_DOCX_DOCUMENT_PART = "word/document.xml"
_DOCX_MAX_MEMBERS = 2_000
_DOCX_MAX_EXPANDED_BYTES = 256 * 1024 * 1024
_DOCX_MAX_XML_BYTES = 100_000_000
_WORD_BREAK_TAGS = frozenset({"br", "cr"})


def _docx_paragraph_text(paragraph) -> str:
    """提取单个 ``w:p`` 的文本；``w:br``/``w:cr`` 转成换行，编号规则保持一行一条。"""
    chunks: list[str] = []

    def walk(node, *, is_root: bool = False) -> None:
        local = _local_name(node.tag)
        if not is_root and local == "p":
            return  # 嵌套段落（文本框）由自身那一行输出
        if local == "t":
            chunks.append(node.text or "")
        elif local == "tab":
            chunks.append("\t")
        elif local in _WORD_BREAK_TAGS:
            chunks.append("\n")
        for child in node:
            walk(child)

    walk(paragraph, is_root=True)
    return "".join(chunks)


def _extract_docx_text(data: bytes) -> str:
    """用标准库（zipfile + ElementTree）从 .docx 中提取纯文本，全程有界读取。"""
    if not data:
        raise StyleGuideError("DOCX 文件为空")
    if not data.startswith(b"PK"):
        raise StyleGuideError("DOCX 文件无法解析：缺少 ZIP 签名，请确认文件未损坏")
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > _DOCX_MAX_MEMBERS:
                raise StyleGuideError(
                    f"DOCX 文件包含过多内部文件: {len(members)}，上限 {_DOCX_MAX_MEMBERS}"
                )
            expanded_bytes = sum(member.file_size for member in members)
            if expanded_bytes > _DOCX_MAX_EXPANDED_BYTES:
                raise StyleGuideError(
                    f"DOCX 解压后内容超过安全上限: {expanded_bytes} 字节，"
                    f"上限 {_DOCX_MAX_EXPANDED_BYTES} 字节"
                )
            if any(member.flag_bits & 0x1 for member in members):
                raise StyleGuideError("不支持加密的 DOCX 文件")
            part = next(
                (
                    member
                    for member in members
                    if member.filename.lower() == _DOCX_DOCUMENT_PART
                ),
                None,
            )
            if part is None:
                raise StyleGuideError("DOCX 文件缺少 word/document.xml，无法提取正文")
            if part.file_size > _DOCX_MAX_XML_BYTES:
                raise StyleGuideError(
                    f"DOCX 正文 XML 过大: {part.file_size} 字节，上限 {_DOCX_MAX_XML_BYTES} 字节"
                )
            with archive.open(part) as handle:
                # 有界读取：不信任 ZIP 头声明的解压后大小。
                xml_bytes = handle.read(_DOCX_MAX_XML_BYTES + 1)
    except StyleGuideError:
        raise
    except BadZipFile as exc:
        raise StyleGuideError("DOCX 文件无法解压，请确认文件未损坏") from exc
    except Exception as exc:  # 损坏的 ZIP 成员可能抛 zlib/OSError 等
        raise StyleGuideError(f"DOCX 文件解析失败: {exc}") from exc

    if len(xml_bytes) > _DOCX_MAX_XML_BYTES:
        raise StyleGuideError(f"DOCX 正文 XML 超过安全上限: {_DOCX_MAX_XML_BYTES} 字节")
    if _contains_xml_doctype(xml_bytes):
        raise StyleGuideError("DOCX 正文 XML 包含 DOCTYPE 或实体声明，已拒绝解析")
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise StyleGuideError(f"DOCX 正文 XML 解析失败: {exc}") from exc

    paragraphs = [element for element in root.iter() if _local_name(element.tag) == "p"]
    if not paragraphs:
        raise StyleGuideError("DOCX 正文未找到段落，无法提取文本")
    return "\n".join(_docx_paragraph_text(paragraph).strip() for paragraph in paragraphs)


def _normalize_style_guide_text(text: str) -> str:
    """统一换行并 strip 两端；空内容抛 ``StyleGuideError``。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise StyleGuideError("风格指南内容为空")
    return normalized


def parse_style_guide_bytes(data: bytes, filename: str) -> str:
    """解析风格指南上传内容：UTF-8 解码、去 BOM、规范化换行、整体 strip。

    ``.docx`` 先从 ``word/document.xml`` 提取纯文本（段落边界保留为换行），
    再走同一条文本规范化路径，因此下游规则解析逻辑完全不变。
    返回去除两端空白的文本正文。校验失败抛 ``StyleGuideError``。
    """
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in _STYLE_GUIDE_SUFFIXES:
        raise StyleGuideError(
            f"不支持的风格指南格式: {suffix}（仅支持 .txt/.md/.markdown/.docx）"
        )
    max_bytes = get_settings().upload_max_bytes
    if len(data) > max_bytes:
        raise StyleGuideError(
            f"风格指南文件过大: {len(data)} 字节，上限 {max_bytes} 字节"
        )
    if suffix == ".docx":
        return _normalize_style_guide_text(_extract_docx_text(data))

    try:
        # utf-8-sig 自动剥离可能存在的 BOM；其他编码（GBK 等）暂不支持，避免静默乱码。
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise StyleGuideError(
            f"风格指南需为 UTF-8 编码（检测到非 UTF-8 字节）: {exc}"
        ) from exc

    return _normalize_style_guide_text(text)


class CorpusParseError(Exception):
    """双语语料解析失败。"""


def parse_corpus_file(
    path: str | Path, *, source_lang: str | None = None, target_lang: str | None = None,
) -> list[dict]:
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise CorpusParseError(f"无法读取语料: {p}") from exc
    return parse_corpus_bytes(data, p.name, source_lang=source_lang, target_lang=target_lang)


def parse_corpus_bytes(
    data: bytes,
    filename: str,
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> list[dict]:
    """从内存字节解析双语语料（上传接口用）。

    TMX 使用调用方指定的语言对，省略时依次参考单元和文件头。
    没有指定译文语种时按文档顺序选取另一语言，跳过缺少有效语言对的单元。
    """
    suffix = Path(filename).suffix.lower()
    try:
        if suffix in {".xlsx", ".xls", ".csv"}:
            return _paired_tables(
                data, filename, source_lang=source_lang, target_lang=target_lang, terminology=False,
            )
        if suffix == ".json":
            obj = read_strict_json(data.decode("utf-8-sig"))
            return _normalize_corpus_list(obj, source_lang or "zh", target_lang or "en")
        if suffix == ".tmx":
            return _parse_tmx_bytes(
                data,
                source_lang=source_lang,
                target_lang=target_lang,
            )
    except CorpusParseError:
        raise
    except Exception as exc:
        raise CorpusParseError(f"语料解析失败: {exc}") from exc

    raise CorpusParseError(
        f"不支持的语料格式: {suffix}（仅支持 .xlsx/.xls/.csv/.json/.tmx）"
    )


# ---------- TMX 语料 ----------



def _normalize_lang(code: str | None) -> str:
    return (code or "").strip().lower().replace("_", "-")


def _pick_variant(
    variants: list[tuple[str, str]],
    wanted: str | None,
) -> tuple[str, str] | None:
    """先精确匹配语言代码，再退化到主语言子标签（如 zh-CN ↔ zh）。"""
    if not wanted:
        return None
    for variant in variants:
        if variant[0] == wanted:
            return variant
    primary = wanted.split("-")[0]
    for variant in variants:
        if variant[0].split("-")[0] == primary:
            return variant
    return None


def _tmx_variants(tu) -> list[tuple[str, str]]:
    """按文档顺序返回 ``<tu>`` 下所有非空 ``(xml:lang, text)`` 变体。"""
    variants: list[tuple[str, str]] = []
    for tuv in tu:
        if _local_name(tuv.tag) != "tuv":
            continue
        lang = _normalize_lang(tuv.get(_XML_LANG_ATTR) or tuv.get("lang"))
        segments = [node for node in tuv if _local_name(node.tag) == "seg"]
        if len(segments) > 1:
            raise CorpusParseError("TMX 语言变体含多个 seg，无法对应原文与译文")
        # A TUV also contains translator notes and properties. Only its SEG
        # is translation content, even if the segment itself is empty.
        text = _inline_text(segments[0]).strip() if segments else ""
        if lang and text:
            variants.append((lang, text))
    return variants


def _select_tmx_pair(
    variants: list[tuple[str, str]],
    source_hint: str,
    target_hint: str,
) -> tuple[str, str] | None:
    """选出一条 ``(source, target)``；没有可用语言对时返回 None（跳过该 tu）。

    调用方语言对优先于 TU 和文件头。缺少译文语种时按文档顺序选用首个不同语言。
    """
    if len(variants) < 2:
        return None
    remaining = list(variants)
    source_variant = _pick_variant(remaining, source_hint)
    if source_variant is None:
        if source_hint:
            return None
        source_variant = next(
            (variant for variant in remaining if variant[0].split("-")[0] != target_hint.split("-")[0]),
            None,
        )
        if source_variant is None:
            return None
    remaining.remove(source_variant)

    target_variant = _pick_variant(remaining, target_hint)
    if target_variant is None:
        if target_hint:
            return None
        target_variant = next(
            (variant for variant in remaining if variant[0].split("-")[0] != source_variant[0].split("-")[0]),
            None,
        )
    if target_variant is None:
        return None
    return source_variant[1], target_variant[1]


def _parse_tmx_bytes(
    data: bytes,
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> list[dict]:
    """解析 TMX 语料；无可用语言对的 ``<tu>`` 跳过，不影响整份文件。"""
    max_bytes = get_settings().upload_max_bytes
    if len(data) > max_bytes:
        raise CorpusParseError(
            f"TMX 文件过大: {len(data)} 字节，上限 {max_bytes} 字节"
        )
    if _contains_xml_doctype(data):
        raise CorpusParseError("TMX 文件包含 DOCTYPE 或实体声明，已拒绝解析")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise CorpusParseError(f"TMX 文件无法解析，请确认文件未损坏: {exc}") from exc

    bodies = [element for element in root if _local_name(element.tag) == "body"]
    headers = [element for element in root if _local_name(element.tag) == "header"]
    if _local_name(root.tag) != "tmx" or len(bodies) != 1 or len(headers) > 1:
        raise CorpusParseError("TMX 必须包含唯一的 body，且最多只能有一个 header")
    header_source = _normalize_lang(headers[0].get("srclang")) if headers else ""
    explicit_source = _normalize_lang(source_lang)
    target_hint = _normalize_lang(target_lang)

    entries: list[dict] = []
    for tu in bodies[0]:
        if _local_name(tu.tag) != "tu":
            continue
        language = explicit_source or _normalize_lang(tu.get("srclang")) or header_source
        source_hint = "" if language == "*all*" else language
        pair = _select_tmx_pair(_tmx_variants(tu), source_hint, target_hint)
        if pair is None:
            continue
        entries.append({"source": pair[0], "target": pair[1]})
    return entries


def _normalize_corpus_list(obj, source_lang: str, target_lang: str) -> list[dict]:
    if not isinstance(obj, list):
        raise CorpusParseError("JSON 语料必须是数组")
    out = []
    previous_keys = None
    for number, item in enumerate(obj, 1):
        if not isinstance(item, dict):
            raise CorpusParseError(f"JSON 第 {number} 行须为语料对象")
        try:
            keys = tuple(item)
            if keys != previous_keys:
                fields = _paired_columns(keys, source_lang, target_lang, _CORPUS_FIELDS, positional=False)
                previous_keys = keys
            if not fields:
                raise ValueError("缺少原文或译文")
            entry = _paired_row(tuple(item.values()), fields)
        except (TypeError, ValueError) as exc:
            raise CorpusParseError(f"JSON 第 {number} 行：{exc}") from exc
        if entry:
            out.append(entry)
    return out


def parse_text_file(
    path: str | Path,
    *,
    content_scope: dict | None = None,
    source_lang: str = "zh",
) -> list[dict]:
    """从磁盘读取待翻译文本，返回 ``[{source, content_type}, ...]``。"""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"文件不存在: {p}")
    return parse_text_bytes(p.read_bytes(), p.name, content_scope=content_scope, source_lang=source_lang)


def parse_text_bytes(
    data: bytes,
    filename: str,
    *,
    content_scope: dict | None = None,
    source_lang: str = "zh",
    infer_dialog: bool = False,
) -> list[dict]:
    """从内存字节解析待翻译文本（上传接口用）。

    支持：
    - .txt   每行一句，按 ``\\n`` 切分（content_type 始终为 None）
    - .csv   多列。优先取 ``中文/原文/source`` 列；可选 ``content_type/文本类型`` 列
    - .xlsx/.xls  同上
    - .json  字符串数组 ``["...", "..."]`` 或对象数组 ``[{"source": "...", "content_type": "..."}, ...]``

    返回 ``[{source: str, content_type: str | None}, ...]``。
    """
    suffix = Path(filename).suffix.lower()
    if suffix in {".csv", ".txt"} and b"\0" in data:
        raise ValueError("文件含空字符，请另存为 UTF-8 文本")
    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"TXT 文件需为 UTF-8 编码: {exc}") from exc
        lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]
        return [{"source": line, "content_type": None} for line in lines]

    if suffix == ".csv":
        try:
            df = pd.read_csv(io.BytesIO(data), header=None, dtype=str, keep_default_na=False)
        except Exception as exc:
            raise ValueError(f"CSV 解析失败: {exc}") from exc
        return _extract_source_with_type(df, source_lang, infer_dialog=infer_dialog)

    if suffix in {".xlsx", ".xls"}:
        workbook_layout = (
            content_scope.get("workbook_layout")
            if isinstance(content_scope, dict)
            else None
        )
        if workbook_layout is not None:
            if not isinstance(workbook_layout, dict):
                raise ValueError("project workbook_layout 必须是对象")
            return _extract_profile_workbook(data, workbook_layout)
        return _visible_translation_sheets(data, source_lang, infer_dialog)

    if suffix == ".json":
        try:
            obj = read_strict_json(data.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"JSON 解析失败: {exc}") from exc
        if not isinstance(obj, list):
            raise ValueError("JSON 输入必须是字符串数组或含 source 的对象数组")
        return _extract_source_from_json(obj, source_lang, infer_dialog)

    raise ValueError(
        f"不支持的待译文件格式: {suffix}（仅支持 .txt/.csv/.xlsx/.xls/.json）"
    )


def _visible_translation_sheets(data: bytes, source_lang: str, infer_dialog: bool) -> list[dict]:
    """Parse visible Excel sheets in tab order, keeping custom layouts separate."""
    try:
        workbook = pd.ExcelFile(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Excel 解析失败: {exc}") from exc

    rows = []
    with workbook as book:
        visible = glossary_import.visible_sheet_names(book)
        for title in visible:
            try:
                frame = book.parse(title, header=None, dtype=str, keep_default_na=False)
                frame = frame.replace(r"^\s*$", None, regex=True).dropna(how="all")
                if frame.empty:
                    continue
                rows.extend(_extract_source_with_type(
                    frame, source_lang, allow_positional=len(visible) == 1, infer_dialog=infer_dialog,
                ))
            except Exception as exc:
                raise ValueError(f"工作表「{title}」：{exc}") from exc
    return rows


def _worksheet_row(value) -> int:
    if isinstance(value, str) and value.strip().isdecimal():
        return int(value)
    if type(value) is not int:
        raise ValueError("Excel 行号必须为整数")
    return value


def _extract_profile_workbook(data: bytes, layout: dict) -> list[dict]:
    sheet = str(layout.get("sheet") or "").strip()
    sections = layout.get("sections")
    if not sheet or not isinstance(sections, list) or not sections:
        raise ValueError("project workbook_layout 必须声明 sheet 和非空 sections")
    try:
        df = pd.read_excel(
            io.BytesIO(data),
            sheet_name=sheet,
            header=None,
            dtype=object,
            keep_default_na=False,
        )
    except Exception as exc:
        raise ValueError(f"Excel project layout 解析失败: {exc}") from exc

    out: list[dict] = []
    if not all(isinstance(section, dict) for section in sections):
        raise ValueError("project workbook_layout.sections 必须是对象数组")
    for section in sections:
        section_id = str(section.get("id") or "unnamed")
        try:
            row_start = _worksheet_row(section["row_start"])
            row_end = _worksheet_row(section.get("row_end", row_start))
            source_index = _excel_column_index(section["source_column"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"project workbook section 非法: {section_id}: {exc}") from exc
        if row_start < 1 or row_end < row_start:
            raise ValueError(f"project workbook section 行范围非法: {section_id}")

        if source_index >= len(df.columns):
            raise ValueError(f"project workbook section 原文列不存在: {section_id}")
        if ("protected_tokens_column" in section
                and _excel_column_index(section["protected_tokens_column"]) >= len(df.columns)):
            raise ValueError(f"project workbook section protected_tokens 列不存在: {section_id}")
        for row_number in range(row_start, min(row_end, len(df.index)) + 1):
            source = _clean(_workbook_cell(df, row_number, source_index))
            if not source:
                continue
            entry: dict = {"source": source, "content_type": None}
            content_type = _section_context_value(
                df,
                row_number,
                section,
                "content_type",
            )
            entry["content_type"] = _clean(content_type) or None

            for field_name in (
                "dialog_id",
                "speaker",
                "addressee",
                "scene_id",
                "relationship_stage",
                "scene_tone",
                "context_note",
            ):
                if field_name not in section and f"{field_name}_column" not in section:
                    continue
                value = _section_context_value(
                    df,
                    row_number,
                    section,
                    field_name,
                )
                cleaner = _clean_context_value if field_name == "addressee" else _clean
                entry[field_name] = cleaner(value) or None

            if "protected_tokens" in section or "protected_tokens_column" in section:
                entry["protected_tokens"] = _protected_tokens(
                    _section_context_value(df, row_number, section, "protected_tokens")
                )
            if section.get("use_row_as_time") is True:
                entry["time"] = float(row_number)
            elif "time" in section or "time_column" in section:
                entry["time"] = _parse_time(
                    _section_context_value(df, row_number, section, "time")
                )
            out.append(entry)
    return out


def _section_context_value(
    df: pd.DataFrame,
    row_number: int,
    section: dict,
    field_name: str,
):
    column_key = f"{field_name}_column"
    if column_key in section:
        column_index = _excel_column_index(section[column_key])
        value = _workbook_cell(df, row_number, column_index)
        if _clean(value):
            return value
    return section.get(field_name)


def _workbook_cell(df: pd.DataFrame, row_number: int, column_index: int):
    row_index = row_number - 1
    if row_index < 0 or row_index >= len(df.index) or column_index >= len(df.columns):
        return None
    return df.iat[row_index, column_index]


def _excel_column_index(value) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 1:
            raise ValueError(f"Excel 列序号必须 >= 1: {value}")
        return value - 1
    label = str(value or "").strip().upper()
    if not label or any(character < "A" or character > "Z" for character in label):
        raise ValueError(f"Excel 列名非法: {value!r}")
    index = 0
    for character in label:
        index = index * 26 + ord(character) - ord("A") + 1
    return index - 1


def _text_columns(
    columns: Iterable, source_lang: str, *, allow_positional: bool = False, infer_dialog: bool = False
) -> dict[str, int]:
    """Select the same source and metadata for CSV, Excel and JSON object rows."""
    headers = ["_".join(_clean(c).casefold().split()) for c in columns]
    positions: dict[str, list[int]] = {}
    for i, name in enumerate(headers):
        positions.setdefault(name, []).append(i)

    def first(names: Iterable[str]) -> int | None:
        for name in names:
            if name in positions:
                if len(positions[name]) != 1:
                    raise ValueError(f"待译文件重复列名「{name}」，请保留一列")
                return positions[name][0]
        return None

    source = first(("source", "source_text", "src", "原文", "源文", "待译文本"))
    if source is None:
        # A plain "id" usually means a row/dialog identifier. Prefer an unambiguous
        # Indonesian label if one is present. Never consume the same column twice.
        language_columns = {
            name: header_language(name.replace("_", "-"))
            for name in positions if glossary_import.column_role(name) != "target"
        }
        source = first(name for name, lang in language_columns.items() if lang == source_lang and name != "id")
        if source is None:
            source = first(("text", "id") if source_lang == "id" else ("text",))
        if source is None:
            # Keep historical custom first-column layouts, but don't translate an
            # identifier or an existing target column under the wrong language.
            reserved = {alias for aliases in _TEXT_COLUMNS.values() for alias in aliases}
            if (
                not allow_positional or not headers or headers[0] in reserved
                or any(lang for name, lang in language_columns.items() if name != "id")
                or any(name in _TARGET_ALIASES or glossary_import.column_role(name) is not None for name in headers)
            ):
                raise ValueError(f"缺少原文列，请使用 source 或 {source_lang}")
            source = 0
    fields = {"source": source}
    for field, aliases in _TEXT_COLUMNS.items():
        index = first(aliases)
        if index is not None and index != source:
            fields[field] = index
    # A bare id is often a string key in a localization file. Only infer a
    # dialogue from it when a second column provides dialogue context.
    if (infer_dialog and "dialog_id" in fields and headers[fields["dialog_id"]] == "id"
            and not (fields.keys() - {"source", "dialog_id", "content_type", "protected_tokens"})):
        del fields["dialog_id"]
    return fields


def _text_row(values: tuple, fields: dict[str, int]) -> dict | None:
    raw = values[fields["source"]]
    if isinstance(raw, (list, dict, bool)):
        raise TypeError("原文必须是文本或数字")
    source = _clean(raw)
    if not source:
        return None
    row = {"source": source, "content_type": None}
    for name, index in fields.items():
        if name == "source":
            continue
        value = values[index]
        if name == "protected_tokens":
            row[name] = _protected_tokens(value)
        elif isinstance(value, (bool, dict, list)) and not (
            name == "addressee" and isinstance(value, list)
            and all(not isinstance(v, (bool, dict, list)) for v in value)
        ):
            raise ValueError(f"{name} 必须是文本或数字")
        elif name == "time":
            row[name] = _parse_time(value)
        else:
            cleaner = _clean_context_value if name == "addressee" else _clean
            row[name] = cleaner(value) or None
    return row


def _extract_source_with_type(
    frame: pd.DataFrame, source_lang: str, *, allow_positional: bool = True, infer_dialog: bool = False
) -> list[dict]:
    # Read the header as data so pandas cannot silently rename duplicate columns
    # or treat an extra field in the first data row as an index.
    if frame.empty:
        return []
    rows = frame.itertuples(index=False, name=None)
    fields = _text_columns(next(rows), source_lang, allow_positional=allow_positional, infer_dialog=infer_dialog)
    return [item for row in rows if (item := _text_row(row, fields)) is not None]


def _parse_time(value) -> float | None:
    """Convert Excel clocks and subtitle timestamps to seconds for dialog sorting."""
    text = _clean(value)
    clock = re.fullmatch(r"(\d{1,2}):([0-5]\d):([0-5]\d(?:[.,]\d+)?)", text)
    if clock:
        return int(clock[1]) * 3600 + int(clock[2]) * 60 + float(clock[3].replace(",", "."))
    try:
        result = float(text)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _clean_context_value(value) -> str:
    if isinstance(value, (list, tuple, set)):
        return " | ".join(part for item in value if (part := _clean(item)))
    return _clean(value)


def _extract_source_from_json(obj: list, source_lang: str, infer_dialog: bool) -> list[dict]:
    out = []
    previous_keys = None
    for number, item in enumerate(obj, 1):
        if isinstance(item, str):
            if item.strip():
                out.append({"source": item.strip(), "content_type": None})
            continue
        try:
            if not isinstance(item, dict):
                raise TypeError("必须是字符串或原文对象")
            keys = tuple(item)
            if keys != previous_keys:
                fields = _text_columns(keys, source_lang, infer_dialog=infer_dialog)
                previous_keys = keys
            entry = _text_row(tuple(item.values()), fields)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"JSON 第 {number} 行：{exc}") from exc
        if entry is not None:
            out.append(entry)
    return out


def _extract_sources_only(items: list[dict]) -> list[str]:
    """辅助函数：从解析结果中提取纯 source 字符串列表（向后兼容）。"""
    return [item["source"] for item in items]


# ---------- docx 内嵌图片（风格指南识图，MVP 2.0 T10） ----------

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


def extract_docx_images(
    data: bytes,
    *,
    max_images: int = 8,
    max_image_bytes: int = 4 * 1024 * 1024,
) -> list[tuple[str, bytes]]:
    """从 .docx 里取出内嵌图片，返回 ``[(mime, bytes)]``。

    纯图片参考的文档未必有可翻译文字，但截图里的界面文本与格式规则对本地化有约束力。
    这里是**有界**读取：图片数量与单张大小都有上限，且只读 word/media/ 下的常见格式，
    避免恶意文档用膨胀的媒体文件耗尽内存。任何异常都返回已取到的部分。
    """

    if not data:
        return []
    images: list[tuple[str, bytes]] = []
    try:
        with ZipFile(io.BytesIO(data)) as archive:
            names = [
                name
                for name in archive.namelist()
                if name.startswith("word/media/")
                and Path(name).suffix.lower() in _IMAGE_SUFFIXES
            ]
            for name in sorted(names)[:max_images]:
                suffix = Path(name).suffix.lower()
                try:
                    with archive.open(name) as member:
                        payload = member.read(max_image_bytes + 1)
                except (OSError, BadZipFile, RuntimeError):
                    continue
                if not payload or len(payload) > max_image_bytes:
                    continue
                images.append((_IMAGE_MIME[suffix], payload))
    except (BadZipFile, OSError):
        return []
    return images
