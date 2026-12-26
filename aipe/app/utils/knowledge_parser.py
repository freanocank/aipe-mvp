from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from app.config import MIN_KB_CHUNK_SIZE

ALLOWED_KNOWLEDGE_SUFFIXES = frozenset({".md", ".markdown", ".pdf", ".csv"})


class KnowledgeParseError(ValueError):
    pass


@dataclass(frozen=True)
class KnowledgeSection:
    text: str
    title: str | None = None
    page: int | None = None
    row: int | None = None


@dataclass(frozen=True)
class KnowledgeChunk:
    text: str
    title: str | None = None
    page: int | None = None
    row: int | None = None


def parse_and_chunk_knowledge(
    data: bytes,
    filename: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 120,
    max_extracted_chars: int = 2_000_000,
    max_chunks: int = 5000,
) -> list[KnowledgeChunk]:
    if chunk_size < MIN_KB_CHUNK_SIZE:
        raise ValueError(f"chunk_size 不可小于 {MIN_KB_CHUNK_SIZE}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须大于等于 0 且小于 chunk_size")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_KNOWLEDGE_SUFFIXES:
        supported = "/".join(sorted(ALLOWED_KNOWLEDGE_SUFFIXES))
        raise KnowledgeParseError(
            f"不支持的知识库格式: {suffix or '<无扩展名>'}（支持 {supported}）"
        )

    if suffix in {".md", ".markdown"}:
        sections = _parse_markdown(data)
    elif suffix == ".pdf":
        sections = _parse_pdf(data)
    else:
        sections = _parse_csv(data)

    extracted_chars = sum(len(section.text) for section in sections)
    if extracted_chars == 0:
        raise KnowledgeParseError("知识库文档为空或未提取到文本")
    if extracted_chars > max_extracted_chars:
        raise KnowledgeParseError(
            f"知识库文档提取文本超过上限 {max_extracted_chars} 字符"
        )

    chunks: list[KnowledgeChunk] = []
    for section in sections:
        for text in _chunk_text(section.text, chunk_size, chunk_overlap):
            chunks.append(
                KnowledgeChunk(
                    text=text,
                    title=section.title,
                    page=section.page,
                    row=section.row,
                )
            )
            if len(chunks) > max_chunks:
                raise KnowledgeParseError(f"知识库文档分块超过上限 {max_chunks}")
    if not chunks:
        raise KnowledgeParseError("知识库文档为空或未生成有效分块")
    return chunks


def _decode_utf8(data: bytes, *, label: str) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise KnowledgeParseError(f"{label} 文件需为 UTF-8 编码") from exc


def _parse_markdown(data: bytes) -> list[KnowledgeSection]:
    text = (
        _decode_utf8(data, label="Markdown").replace("\r\n", "\n").replace("\r", "\n")
    )
    sections: list[KnowledgeSection] = []
    title: str | None = None
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(KnowledgeSection(text=content, title=title))
        body.clear()

    for line in text.splitlines():
        match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", line)
        if match:
            flush()
            title = match.group(1).strip()
            continue
        body.append(line.rstrip())
    flush()
    return sections


def _parse_pdf(data: bytes) -> list[KnowledgeSection]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise KnowledgeParseError("PDF 解析组件未安装") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise KnowledgeParseError("PDF 已加密，无法读取") from exc
            if not unlocked:
                raise KnowledgeParseError("PDF 已加密，无法读取")
        sections = []
        for page_number, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(
                    KnowledgeSection(
                        text=text,
                        title=f"第 {page_number} 页",
                        page=page_number,
                    )
                )
        return sections
    except KnowledgeParseError:
        raise
    except Exception as exc:
        raise KnowledgeParseError(f"PDF 解析失败: {type(exc).__name__}") from exc


def _parse_csv(data: bytes) -> list[KnowledgeSection]:
    text = _decode_utf8(data, label="CSV")
    try:
        reader = csv.DictReader(io.StringIO(text))
        if not reader.fieldnames:
            raise KnowledgeParseError("CSV 缺少表头")
        sections: list[KnowledgeSection] = []
        for row_number, row in enumerate(reader, 1):
            lines = []
            for field in reader.fieldnames:
                value = str(row.get(field) or "").strip()
                if value:
                    lines.append(f"{field.strip()}: {value}")
            if lines:
                sections.append(
                    KnowledgeSection(
                        text="\n".join(lines),
                        title=f"CSV 第 {row_number} 行",
                        row=row_number,
                    )
                )
        return sections
    except KnowledgeParseError:
        raise
    except csv.Error as exc:
        raise KnowledgeParseError("CSV 解析失败") from exc


def _chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        hard_end = min(start + chunk_size, len(normalized))
        end = hard_end
        if hard_end < len(normalized):
            lower_bound = start + max(chunk_size // 2, 1)
            candidates = [
                normalized.rfind(marker, lower_bound, hard_end)
                for marker in ("\n\n", "\n", "。", "！", "？", ". ", "; ", " ")
            ]
            boundary = max(candidates)
            if boundary >= lower_bound:
                end = boundary + 1
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        next_start = max(end - overlap, start + 1)
        if overlap:
            whitespace = normalized.find(" ", next_start, end)
            newline = normalized.find("\n", next_start, end)
            boundary = min(
                (item for item in (whitespace, newline) if item >= 0),
                default=-1,
            )
            if boundary >= 0:
                next_start = boundary + 1
        start = next_start
    return chunks


__all__ = [
    "ALLOWED_KNOWLEDGE_SUFFIXES",
    "KnowledgeChunk",
    "KnowledgeParseError",
    "parse_and_chunk_knowledge",
]
