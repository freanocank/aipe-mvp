"""文件解析工具：术语表 / 双语语料 / 文本输入。

术语表（本期实现）：支持 .xlsx / .xls / .csv，固定两列 `中文` 和 `英语`，
也兼容常见英文别名（source / target / zh / en 等），可选 `category` / `notes` 列。
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable
from zipfile import BadZipFile, ZipFile

import pandas as pd

from app.config import get_settings
from app.errors import StyleGuideError, TerminologyError

_SOURCE_ALIASES = {"中文", "原文", "source", "src", "zh", "zh_cn", "chinese"}
_TARGET_ALIASES = {"英语", "英文", "译文", "target", "tgt", "en", "english"}
_CATEGORY_ALIASES = {"category", "类型", "分类"}
_NOTES_ALIASES = {"notes", "note", "备注", "说明"}
_CONTENT_TYPE_ALIASES = {"content_type", "文本类型", "类型", "type", "category", "分类"}
_DIALOG_ID_ALIASES = {"id", "dialog_id", "对话id", "对话编号", "dialogue_id"}
_SPEAKER_ALIASES = {
    "说话人",
    "speaker",
    "speaker_id",
    "角色",
    "角色信息 无需本地化",
    "name",
    "character",
    "actor",
}
_TIME_ALIASES = {"time", "时间", "时刻", "timestamp", "t"}
_ADDRESSEE_ALIASES = {"addressee", "addressee_id", "addressee_ids", "受话人", "对话对象"}
_SCENE_ID_ALIASES = {"scene_id", "scene id", "场景id", "场景编号"}
_RELATIONSHIP_STAGE_ALIASES = {"relationship_stage", "relationship stage", "关系阶段"}
_SCENE_TONE_ALIASES = {"scene_tone", "scene tone", "场景语气", "情绪语气"}
_CONTEXT_NOTE_ALIASES = {
    "context_note",
    "context note",
    "上下文备注",
    "语境备注",
    "参考信息",
}


def parse_terminology_file(path: str | Path) -> list[dict]:
    """解析术语表文件，返回 ``[{source, target, category?, notes?}]``。

    - 自动忽略空白行
    - 自动去除前后空格
    - 完全相同 (source, target) 的行只保留首次出现；
      同一 source 的不同译法全部保留（语境不同译法可以不同）
    """
    p = Path(path)
    if not p.exists():
        raise TerminologyError(f"文件不存在: {p}")

    suffix = p.suffix.lower()
    try:
        if suffix in {".xlsx", ".xls"}:
            sheets = pd.read_excel(p, dtype=str, sheet_name=None)
            return _normalize_terminology_sheets(sheets)
        elif suffix == ".csv":
            df = pd.read_csv(p, dtype=str)
        else:
            raise TerminologyError(f"不支持的术语表格式: {suffix}（仅支持 .xlsx/.xls/.csv）")
    except TerminologyError:
        raise
    except Exception as exc:  # pandas/openpyxl 抛出的解析异常统一包装
        raise TerminologyError(f"术语表解析失败: {exc}") from exc

    return _normalize_terminology_df(df)


def parse_terminology_bytes(data: bytes, filename: str) -> list[dict]:
    """从内存字节解析术语表（用于上传接口，避免落盘）。"""
    suffix = Path(filename).suffix.lower()
    import io

    try:
        if suffix in {".xlsx", ".xls"}:
            sheets = pd.read_excel(io.BytesIO(data), dtype=str, sheet_name=None)
            return _normalize_terminology_sheets(sheets)
        elif suffix == ".csv":
            df = pd.read_csv(io.BytesIO(data), dtype=str)
        else:
            raise TerminologyError(f"不支持的术语表格式: {suffix}（仅支持 .xlsx/.xls/.csv）")
    except TerminologyError:
        raise
    except Exception as exc:
        raise TerminologyError(f"术语表解析失败: {exc}") from exc

    return _normalize_terminology_df(df)


def _normalize_terminology_sheets(sheets: dict[str, pd.DataFrame]) -> list[dict]:
    entries: list[dict] = []
    seen_sources: set[str] = set()
    multi_sheet = len(sheets) > 1

    for sheet_name, df in sheets.items():
        if df.empty:
            continue
        if multi_sheet and not _has_named_term_columns(df.columns):
            continue
        for entry in _normalize_terminology_df(df):
            source = entry["source"]
            if source in seen_sources:
                continue
            seen_sources.add(source)
            if multi_sheet and not entry.get("category"):
                entry["category"] = str(sheet_name).strip()
            entries.append(entry)
    return entries


def _has_named_term_columns(columns: Iterable) -> bool:
    normalized = {str(column).strip().lower() for column in columns}
    return bool(normalized & _SOURCE_ALIASES) and bool(normalized & _TARGET_ALIASES)


def _normalize_terminology_df(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []

    col_map = _resolve_columns(df.columns)
    src_col = col_map["source"]
    tgt_col = col_map["target"]

    entries: list[dict] = []
    # 去重键是 (source, target) 而不是 source：同一原文在不同语境下可以有不同
    # 译法，静默丢掉其中一条会让译员拿不到完整术语。完全重复的行仍然只保留一条。
    seen_pairs: set[tuple[str, str]] = set()

    for _, row in df.iterrows():
        source = _clean(row.get(src_col))
        target = _clean(row.get(tgt_col))
        if not source or not target:
            continue
        pair = (source, target)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)

        entry: dict = {"source": source, "target": target}
        if cat_col := col_map.get("category"):
            if v := _clean(row.get(cat_col)):
                entry["category"] = v
        if notes_col := col_map.get("notes"):
            if v := _clean(row.get(notes_col)):
                entry["notes"] = v
        entries.append(entry)

    return entries


def _resolve_columns(columns: Iterable) -> dict[str, str]:
    """根据列名别名解析出 source/target/category/notes 实际列名。"""
    norm = {str(c).strip().lower(): str(c) for c in columns}

    def find(aliases: set[str]) -> str | None:
        for alias in aliases:
            if alias.lower() in norm:
                return norm[alias.lower()]
        return None

    src = find(_SOURCE_ALIASES)
    tgt = find(_TARGET_ALIASES)

    # 退化策略：若严格匹配未命中，按列序取前两列。
    if src is None or tgt is None:
        cols = list(columns)
        if len(cols) < 2:
            raise TerminologyError(
                f"术语表至少需要 2 列（中文/英语），实际列: {cols}"
            )
        src = src or str(cols[0])
        tgt = tgt or str(cols[1])

    out: dict[str, str] = {"source": src, "target": tgt}
    if cat := find(_CATEGORY_ALIASES):
        out["category"] = cat
    if notes := find(_NOTES_ALIASES):
        out["notes"] = notes
    return out


def _clean(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    s = str(value).strip()
    if s.lower() == "nan":
        return ""
    return s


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


_CORPUS_SOURCE_ALIASES = _SOURCE_ALIASES | {"原文"}
_CORPUS_TARGET_ALIASES = _TARGET_ALIASES | {"译文"}
_CORPUS_CONTEXT_ALIASES = {"context", "上下文", "场景", "scene", "note", "备注"}
_CORPUS_STATUS_ALIASES = {"status", "状态", "审校状态", "review_status", "state", "级别"}


class CorpusParseError(Exception):
    """双语语料解析失败。"""


def parse_corpus_file(path: str | Path) -> list[dict]:
    """解析双语语料文件 (xlsx/xls/csv/json/tmx)，返回 ``[{source, target, context?}]``。"""
    p = Path(path)
    if not p.exists():
        raise CorpusParseError(f"文件不存在: {p}")
    suffix = p.suffix.lower()
    try:
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(p, dtype=str)
            return _normalize_corpus_df(df)
        if suffix == ".csv":
            df = pd.read_csv(p, dtype=str)
            return _normalize_corpus_df(df)
        if suffix == ".json":
            import json

            data = json.loads(p.read_text(encoding="utf-8"))
            return _normalize_corpus_list(data)
        if suffix == ".tmx":
            return _parse_tmx_bytes(p.read_bytes())
    except CorpusParseError:
        raise
    except Exception as exc:
        raise CorpusParseError(f"语料解析失败: {exc}") from exc

    raise CorpusParseError(
        f"不支持的语料格式: {suffix}（仅支持 .xlsx/.xls/.csv/.json/.tmx）"
    )


def parse_corpus_bytes(
    data: bytes,
    filename: str,
    *,
    source_lang: str | None = None,
    target_lang: str | None = None,
) -> list[dict]:
    """从内存字节解析双语语料（上传接口用）。

    ``.tmx`` 按 ``<tu>`` / ``<tuv xml:lang>`` 选取源/目标语言变体：``source_lang`` /
    ``target_lang`` 或 ``<header srclang>`` 命中对应变体时使用该语言对，命中不到则
    跳过该 ``<tu>``（避免猜错语向）；完全没有语言线索时按文档顺序取前两个变体。
    """
    suffix = Path(filename).suffix.lower()
    import json

    try:
        if suffix in {".xlsx", ".xls"}:
            df = pd.read_excel(io.BytesIO(data), dtype=str)
            return _normalize_corpus_df(df)
        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(data), dtype=str)
            return _normalize_corpus_df(df)
        if suffix == ".json":
            obj = json.loads(data.decode("utf-8-sig"))
            return _normalize_corpus_list(obj)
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
        text = _inline_text(tuv).strip()
        if lang and text:
            variants.append((lang, text))
    return variants


def _select_tmx_pair(
    variants: list[tuple[str, str]],
    source_hint: str,
    target_hint: str,
) -> tuple[str, str] | None:
    """选出一条 ``(source, target)``；没有可用语言对时返回 None（跳过该 tu）。

    有 hint（调用方语言对或 ``<header srclang>``）时必须匹配到对应变体，否则
    宁可跳过也不猜错语向；完全没有 hint 时按 TMX 文档顺序取前两个变体。
    """
    if len(variants) < 2:
        return None
    remaining = list(variants)
    source_variant = _pick_variant(remaining, source_hint)
    if source_variant is None:
        if source_hint:
            return None
        source_variant = remaining.pop(0)
    else:
        remaining.remove(source_variant)

    target_variant = _pick_variant(remaining, target_hint)
    if target_variant is None:
        if target_hint:
            return None
        target_variant = next(
            (variant for variant in remaining if variant[0] != source_variant[0]),
            None,
        )
    if target_variant is None:
        return None
    return source_variant[1], target_variant[1]


def _tmx_header_source_lang(root) -> str:
    for element in root.iter():
        if _local_name(element.tag) == "header":
            return element.get("srclang") or ""
    return ""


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

    header_source = _normalize_lang(_tmx_header_source_lang(root))
    source_hint = _normalize_lang(source_lang) or header_source
    target_hint = _normalize_lang(target_lang)

    entries: list[dict] = []
    for tu in root.iter():
        if _local_name(tu.tag) != "tu":
            continue
        pair = _select_tmx_pair(_tmx_variants(tu), source_hint, target_hint)
        if pair is None:
            continue
        entries.append({"source": pair[0], "target": pair[1]})
    return entries


def _normalize_corpus_df(df: pd.DataFrame) -> list[dict]:
    if df.empty:
        return []
    col_map = _resolve_corpus_columns(df.columns)
    src_col, tgt_col = col_map["source"], col_map["target"]
    ctx_col = col_map.get("context")
    status_col = col_map.get("status")

    out: list[dict] = []
    for _, row in df.iterrows():
        src = _clean(row.get(src_col))
        tgt = _clean(row.get(tgt_col))
        if not src or not tgt:
            continue
        entry: dict = {"source": src, "target": tgt}
        if ctx_col:
            ctx = _clean(row.get(ctx_col))
            if ctx:
                entry["context"] = ctx
        if status_col:
            st = _clean(row.get(status_col))
            if st:
                entry["status"] = st
        out.append(entry)
    return out


def _normalize_corpus_list(obj) -> list[dict]:
    if not isinstance(obj, list):
        raise CorpusParseError("JSON 语料必须是数组：[{source, target, context?}, ...]")
    src_lc = {a.lower() for a in _CORPUS_SOURCE_ALIASES}
    tgt_lc = {a.lower() for a in _CORPUS_TARGET_ALIASES}
    ctx_lc = {a.lower() for a in _CORPUS_CONTEXT_ALIASES}
    status_lc = {a.lower() for a in _CORPUS_STATUS_ALIASES}
    out: list[dict] = []
    for item in obj:
        if not isinstance(item, dict):
            continue
        src = ""
        tgt = ""
        ctx: str | None = None
        st: str | None = None
        for key in item.keys():
            kl = str(key).strip().lower()
            if not src and kl in src_lc:
                src = _clean(item[key])
            elif not tgt and kl in tgt_lc:
                tgt = _clean(item[key])
            elif ctx is None and kl in ctx_lc:
                v = _clean(item[key])
                ctx = v or None
            elif st is None and kl in status_lc:
                v = _clean(item[key])
                st = v or None
        if not src or not tgt:
            continue
        entry: dict = {"source": src, "target": tgt}
        if ctx:
            entry["context"] = ctx
        if st:
            entry["status"] = st
        out.append(entry)
    return out


def _resolve_corpus_columns(columns: Iterable) -> dict[str, str]:
    norm = {str(c).strip().lower(): str(c) for c in columns}

    def find(aliases: set[str]) -> str | None:
        for alias in aliases:
            if alias.lower() in norm:
                return norm[alias.lower()]
        return None

    src = find(_CORPUS_SOURCE_ALIASES)
    tgt = find(_CORPUS_TARGET_ALIASES)
    if src is None or tgt is None:
        cols = list(columns)
        if len(cols) < 2:
            raise CorpusParseError(f"语料文件至少需要 2 列（原文/译文），实际列: {cols}")
        src = src or str(cols[0])
        tgt = tgt or str(cols[1])
    out: dict[str, str] = {"source": src, "target": tgt}
    if ctx := find(_CORPUS_CONTEXT_ALIASES):
        out["context"] = ctx
    if st := find(_CORPUS_STATUS_ALIASES):
        out["status"] = st
    return out


def parse_text_file(
    path: str | Path,
    *,
    content_scope: dict | None = None,
) -> list[dict]:
    """从磁盘读取待翻译文本，返回 ``[{source, content_type}, ...]``。"""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"文件不存在: {p}")
    return parse_text_bytes(p.read_bytes(), p.name, content_scope=content_scope)


def parse_text_bytes(
    data: bytes,
    filename: str,
    *,
    content_scope: dict | None = None,
    source_lang: str = "zh",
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
    if suffix == ".txt":
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError(f"TXT 文件需为 UTF-8 编码: {exc}") from exc
        lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n") if line.strip()]
        return [{"source": line, "content_type": None} for line in lines]

    if suffix == ".csv":
        import io

        try:
            df = pd.read_csv(io.BytesIO(data), dtype=str)
        except Exception as exc:
            raise ValueError(f"CSV 解析失败: {exc}") from exc
        return _extract_source_with_type(df)

    if suffix in {".xlsx", ".xls"}:
        import io

        workbook_layout = (
            content_scope.get("workbook_layout")
            if isinstance(content_scope, dict)
            else None
        )
        if isinstance(workbook_layout, dict):
            return _extract_profile_workbook(data, workbook_layout)
        if suffix == ".xlsx":
            return _visible_translation_sheets(data, source_lang)
        try:
            df = pd.read_excel(io.BytesIO(data), dtype=str)
        except Exception as exc:
            raise ValueError(f"Excel 解析失败: {exc}") from exc
        return _extract_source_with_type(df)

    if suffix == ".json":
        import json

        try:
            obj = json.loads(data.decode("utf-8-sig"))
        except Exception as exc:
            raise ValueError(f"JSON 解析失败: {exc}") from exc
        return _extract_source_from_json(obj)

    raise ValueError(
        f"不支持的待译文件格式: {suffix}（仅支持 .txt/.csv/.xlsx/.xls/.json）"
    )


def _visible_translation_sheets(data: bytes, source_lang: str) -> list[dict]:
    """Parse visible XLSX sheets in tab order, keeping custom layouts separate."""
    try:
        workbook = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Excel 解析失败: {exc}") from exc

    rows = []
    with workbook:
        visible = [sheet.title for sheet in workbook.book.worksheets if sheet.sheet_state == "visible"]
        for title in visible:
            try:
                frame = workbook.parse(title, header=None, dtype=str, keep_default_na=False)
                frame = frame.replace(r"^\s*$", None, regex=True).dropna(how="all")
                if frame.empty:
                    continue
                headers = [str(value or "").strip().lower().replace(" ", "_") for value in frame.iloc[0]]
                aliases = ["source", "source_text", "src", "原文", "源文", "待译文本", "text", source_lang]
                if source_lang == "zh":
                    aliases.extend(["中文", "zh_cn", "zh-cn", "zh_hans", "zh-hans", "chinese"])
                elif source_lang == "en":
                    aliases.extend(["英文", "英语", "en_us", "en-us", "en_gb", "en-gb", "english"])
                index = next((headers.index(alias) for alias in aliases if alias in headers), None)
                if index is None:
                    if len(visible) > 1:
                        raise ValueError(f"缺少原文列，请使用 source 或 {source_lang}")
                    index = 0  # Legacy single-sheet inputs may have a custom column title.
                body = frame.iloc[1:].copy()
                # Keep only the first occurrence of each header, avoiding duplicate Series.
                headers[index] = "source"
                body.columns = headers
                rows.extend(_extract_source_with_type(body.loc[:, ~body.columns.duplicated()]))
            except Exception as exc:
                raise ValueError(f"工作表「{title}」：{exc}") from exc
    return rows


def _extract_profile_workbook(data: bytes, layout: dict) -> list[dict]:
    import io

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
        )
    except Exception as exc:
        raise ValueError(f"Excel project layout 解析失败: {exc}") from exc

    out: list[dict] = []
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError("project workbook_layout.sections 必须是对象数组")
        section_id = str(section.get("id") or "unnamed")
        try:
            row_start = int(section["row_start"])
            row_end = int(section.get("row_end", row_start))
            source_index = _excel_column_index(section["source_column"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"project workbook section 非法: {section_id}: {exc}") from exc
        if row_start < 1 or row_end < row_start:
            raise ValueError(f"project workbook section 行范围非法: {section_id}")

        for row_number in range(row_start, row_end + 1):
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


def _extract_source_with_type(df: pd.DataFrame) -> list[dict]:
    """从 DataFrame 提取 source 列和可选的 content_type / 对话相关列。

    对话字段采用固定键名透传：``dialog_id`` / ``speaker`` / ``time`` / ``addressee`` /
    ``scene_id`` / ``relationship_stage`` / ``scene_tone`` / ``context_note``。仅在源文件存在
    对应列时附加，避免污染普通文本翻译路径的返回结构。
    """
    if df.empty:
        return []
    norm = {str(c).strip().lower(): str(c) for c in df.columns}

    def _find(aliases: set[str]) -> str | None:
        for alias in aliases:
            if alias.lower() in norm:
                return norm[alias.lower()]
        return None

    # 找 source 列
    src_col = norm.get("source") or _find(_SOURCE_ALIASES) or str(df.columns[0])

    # 找 content_type 列
    type_col = _find(_CONTENT_TYPE_ALIASES)

    # 对话相关列（任一列存在即开启该字段透传）
    id_col = _find(_DIALOG_ID_ALIASES)
    speaker_col = _find(_SPEAKER_ALIASES)
    time_col = _find(_TIME_ALIASES)
    addressee_col = _find(_ADDRESSEE_ALIASES)
    scene_id_col = _find(_SCENE_ID_ALIASES)
    relationship_stage_col = _find(_RELATIONSHIP_STAGE_ALIASES)
    scene_tone_col = _find(_SCENE_TONE_ALIASES)
    context_note_col = _find(_CONTEXT_NOTE_ALIASES)

    # content_type 别名与 dialog_id/speaker/time 在 type/category/name 上可能冲突；
    # 若 type_col 与对话列指向同一物理列，content_type 让位，避免把"说话人"误读成
    # 文本类型。
    if type_col is not None and type_col in {
        id_col,
        speaker_col,
        time_col,
        addressee_col,
        scene_id_col,
        relationship_stage_col,
        scene_tone_col,
        context_note_col,
    }:
        type_col = None

    out: list[dict] = []
    for _, row in df.iterrows():
        src = _clean(row.get(src_col))
        if not src:
            continue
        entry: dict = {"source": src, "content_type": None}
        if type_col:
            ct = _clean(row.get(type_col))
            entry["content_type"] = ct or None
        if id_col:
            entry["dialog_id"] = _clean(row.get(id_col)) or None
        if speaker_col:
            entry["speaker"] = _clean(row.get(speaker_col)) or None
        if time_col:
            entry["time"] = _parse_time(row.get(time_col))
        if addressee_col:
            entry["addressee"] = _clean_context_value(row.get(addressee_col)) or None
        if scene_id_col:
            entry["scene_id"] = _clean(row.get(scene_id_col)) or None
        if relationship_stage_col:
            entry["relationship_stage"] = _clean(row.get(relationship_stage_col)) or None
        if scene_tone_col:
            entry["scene_tone"] = _clean(row.get(scene_tone_col)) or None
        if context_note_col:
            entry["context_note"] = _clean(row.get(context_note_col)) or None
        out.append(entry)
    return out


def _parse_time(value) -> float | None:
    """尝试把单元格解析为浮点时刻；解析失败 / 缺失返回 None。"""
    s = _clean(value)
    if not s:
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _clean_context_value(value) -> str:
    if isinstance(value, (list, tuple, set)):
        return " | ".join(part for item in value if (part := _clean(item)))
    return _clean(value)


def _extract_source_from_json(obj) -> list[dict]:
    if not isinstance(obj, list):
        raise ValueError("JSON 输入必须是数组：[\"...\"] 或 [{\"source\": \"...\"}, ...]")

    src_lc = {a.lower() for a in _SOURCE_ALIASES}
    ct_lc = {a.lower() for a in _CONTENT_TYPE_ALIASES}
    id_lc = {a.lower() for a in _DIALOG_ID_ALIASES}
    speaker_lc = {a.lower() for a in _SPEAKER_ALIASES}
    time_lc = {a.lower() for a in _TIME_ALIASES}
    addressee_lc = {a.lower() for a in _ADDRESSEE_ALIASES}
    scene_id_lc = {a.lower() for a in _SCENE_ID_ALIASES}
    relationship_stage_lc = {a.lower() for a in _RELATIONSHIP_STAGE_ALIASES}
    scene_tone_lc = {a.lower() for a in _SCENE_TONE_ALIASES}
    context_note_lc = {a.lower() for a in _CONTEXT_NOTE_ALIASES}
    reserved_context_lc = (
        id_lc
        | speaker_lc
        | time_lc
        | addressee_lc
        | scene_id_lc
        | relationship_stage_lc
        | scene_tone_lc
        | context_note_lc
    )

    out: list[dict] = []
    for item in obj:
        if isinstance(item, str):
            s = item.strip()
            if s:
                out.append({"source": s, "content_type": None})
            continue
        if not isinstance(item, dict):
            continue
        src: str | None = None
        ct: str | None = None
        did: str | None = None
        speaker: str | None = None
        ts: float | None = None
        addressee: str | None = None
        scene_id: str | None = None
        relationship_stage: str | None = None
        scene_tone: str | None = None
        context_note: str | None = None
        has_id = has_speaker = has_time = False
        has_addressee = has_scene_id = has_relationship_stage = False
        has_scene_tone = has_context_note = False
        for key, value in item.items():
            kl = str(key).strip().lower()
            if src is None and kl in src_lc:
                src = _clean(value)
            elif ct is None and kl in ct_lc and kl not in reserved_context_lc:
                ct = _clean(value)
            elif kl in id_lc:
                has_id = True
                did = _clean(value) or None
            elif kl in speaker_lc:
                has_speaker = True
                speaker = _clean(value) or None
            elif kl in time_lc:
                has_time = True
                ts = _parse_time(value)
            elif kl in addressee_lc:
                has_addressee = True
                addressee = _clean_context_value(value) or None
            elif kl in scene_id_lc:
                has_scene_id = True
                scene_id = _clean(value) or None
            elif kl in relationship_stage_lc:
                has_relationship_stage = True
                relationship_stage = _clean(value) or None
            elif kl in scene_tone_lc:
                has_scene_tone = True
                scene_tone = _clean(value) or None
            elif kl in context_note_lc:
                has_context_note = True
                context_note = _clean(value) or None
        if not src:
            continue
        entry: dict = {"source": src, "content_type": ct or None}
        if has_id:
            entry["dialog_id"] = did
        if has_speaker:
            entry["speaker"] = speaker
        if has_time:
            entry["time"] = ts
        if has_addressee:
            entry["addressee"] = addressee
        if has_scene_id:
            entry["scene_id"] = scene_id
        if has_relationship_stage:
            entry["relationship_stage"] = relationship_stage
        if has_scene_tone:
            entry["scene_tone"] = scene_tone
        if has_context_note:
            entry["context_note"] = context_note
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
