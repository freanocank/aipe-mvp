"""风格指南 .docx 支持：段落抽取、边界保留、安全校验与下游规则解析。

docx 固定装置在测试内用 zipfile 现场构造，不向仓库添加二进制样例。
"""

from __future__ import annotations

import io
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from fastapi.testclient import TestClient

from app.errors import StyleGuideError
from app.main import app
from app.services.style_guide_service import (
    ContentType,
    StyleGuideService,
    get_style_guide_service,
)
from app.utils import file_parser
from app.utils.file_parser import parse_style_guide_bytes

_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def build_docx(paragraphs: list[str], *, extra_members: dict[str, bytes] | None = None) -> bytes:
    """用标准库现场拼一个最小 .docx（ZIP + word/document.xml）。"""
    body = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'
        for text in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{_WORD_NS}"><w:body>{body}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document)
        for name, payload in (extra_members or {}).items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def test_docx_style_guide_extracts_plain_text():
    raw = build_docx(["一、总则", "1. 术语统一", "2. 语气自然"])

    assert parse_style_guide_bytes(raw, "风格指南.docx") == "一、总则\n1. 术语统一\n2. 语气自然"


def test_docx_keeps_numbered_rules_one_per_line():
    raw = build_docx(["1. 第一条规则", "2. 第二条规则", "3. 第三条规则"])

    text = parse_style_guide_bytes(raw, "style_guide.docx")

    assert text.splitlines() == ["1. 第一条规则", "2. 第二条规则", "3. 第三条规则"]


def test_docx_soft_breaks_and_tabs_are_preserved():
    body = (
        "<w:p><w:r><w:t>1. 规则一</w:t><w:br/><w:t>2. 规则二</w:t>"
        "<w:tab/><w:t>缩进说明</w:t></w:r></w:p>"
    )
    document = (
        f'<w:document xmlns:w="{_WORD_NS}"><w:body>{body}</w:body></w:document>'
    )
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", document)

    text = parse_style_guide_bytes(buffer.getvalue(), "style_guide.docx")

    assert text == "1. 规则一\n2. 规则二\t缩进说明"


def test_docx_text_runs_through_the_existing_rule_parser():
    raw = build_docx(
        [
            "通用规则：术语必须一致。",
            "分类别规范细则",
            "# **一、** **UI文本**",
            "1. 按钮文案不超过 5 个词。",
        ]
    )

    text = parse_style_guide_bytes(raw, "style_guide.docx")
    service = StyleGuideService()
    service.load(text, filename="style_guide.docx")

    assert service.loaded is True
    assert service.get_general_rules() == "通用规则：术语必须一致。"
    assert "按钮文案不超过 5 个词。" in service.get_type_rules(ContentType.UI)


def test_style_guide_service_load_from_dir_supports_docx(tmp_path):
    (tmp_path / "guide.docx").write_bytes(build_docx(["1. 保持简洁", "2. 保留术语"]))
    (tmp_path / "notes.txt").write_text("1. 文本兜底", encoding="utf-8")

    service = StyleGuideService()

    assert service.load_from_dir(tmp_path) is True
    # .txt 优先级高于 .docx，确保既有启动期行为不变。
    assert service.get_rules() == "1. 文本兜底"


@pytest.mark.parametrize(
    "raw",
    [b"", b"this is not a docx archive", build_docx([])],
    ids=["empty-payload", "not-a-zip", "no-paragraphs"],
)
def test_docx_malformed_payloads_are_rejected(raw):
    with pytest.raises(StyleGuideError):
        parse_style_guide_bytes(raw, "style_guide.docx")


def test_docx_without_document_part_is_rejected():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("docProps/app.xml", b"<Properties/>")

    with pytest.raises(StyleGuideError, match="word/document.xml"):
        parse_style_guide_bytes(buffer.getvalue(), "style_guide.docx")


def test_docx_broken_document_xml_is_rejected():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"<w:document><w:body>")

    with pytest.raises(StyleGuideError, match="解析失败"):
        parse_style_guide_bytes(buffer.getvalue(), "style_guide.docx")


def test_docx_document_xml_with_doctype_is_rejected():
    payload = (
        b'<?xml version="1.0"?><!DOCTYPE w:document [<!ENTITY boom "boom">]>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b"<w:body/></w:document>"
    )
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", payload)

    with pytest.raises(StyleGuideError, match="DOCTYPE"):
        parse_style_guide_bytes(buffer.getvalue(), "style_guide.docx")


def test_docx_zip_bomb_and_member_explosion_are_rejected(monkeypatch):
    monkeypatch.setattr(file_parser, "_DOCX_MAX_EXPANDED_BYTES", 64)
    with pytest.raises(StyleGuideError, match="解压后内容超过安全上限"):
        parse_style_guide_bytes(build_docx(["正文"] * 20), "style_guide.docx")

    monkeypatch.setattr(file_parser, "_DOCX_MAX_EXPANDED_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(file_parser, "_DOCX_MAX_MEMBERS", 2)
    with pytest.raises(StyleGuideError, match="过多内部文件"):
        parse_style_guide_bytes(
            build_docx(["正文"], extra_members={"word/a.xml": b"<a/>", "word/b.xml": b"<b/>"}),
            "style_guide.docx",
        )


def test_docx_oversized_payload_is_rejected_before_unzip(monkeypatch):
    monkeypatch.setattr(file_parser.get_settings(), "upload_max_bytes", 32)
    oversized = b"PK" + b"x" * 33

    with pytest.raises(StyleGuideError, match="风格指南文件过大"):
        parse_style_guide_bytes(oversized, "style_guide.docx")


def test_docx_suffix_is_registered_and_error_message_lists_it():
    assert ".docx" in file_parser._STYLE_GUIDE_SUFFIXES

    with pytest.raises(StyleGuideError) as excinfo:
        parse_style_guide_bytes(b"x", "style_guide.pdf")

    assert ".docx" in str(excinfo.value)


def test_style_guide_upload_endpoint_accepts_docx_and_rejects_broken_ones():
    """端到端：/style-guide/upload 接受 docx 字节，坏文件返回 400 中文错误。"""
    service = get_style_guide_service()
    previous_rules, previous_name = service.get_rules(), service.filename
    try:
        with TestClient(app) as client:
            uploaded = client.post(
                "/api/v1/style-guide/upload",
                files={
                    "file": (
                        "风格指南.docx",
                        build_docx(["1. 术语统一", "2. 语气自然"]),
                        "application/octet-stream",
                    )
                },
            )
            broken = client.post(
                "/api/v1/style-guide/upload",
                files={"file": ("broken.docx", b"not a docx archive", "application/octet-stream")},
            )
    finally:
        service.clear()
        if previous_rules:
            service.load(previous_rules, filename=previous_name)

    assert uploaded.status_code == 200, uploaded.text
    assert uploaded.json()["line_count"] == 2
    assert uploaded.json()["char_count"] == len("1. 术语统一\n2. 语气自然")

    assert broken.status_code == 400
    assert "DOCX" in broken.json()["detail"]


def test_large_style_guide_uses_configured_byte_limit(monkeypatch):
    raw = ("UI labels should be concise.\n" * 50_000).encode()
    assert len(raw) > 1024 * 1024
    monkeypatch.setattr(file_parser.get_settings(), "upload_max_bytes", len(raw))
    assert parse_style_guide_bytes(raw, "guide.md") == raw.decode().strip()
    with pytest.raises(StyleGuideError, match="过大"):
        parse_style_guide_bytes(raw + b"x", "guide.md")
