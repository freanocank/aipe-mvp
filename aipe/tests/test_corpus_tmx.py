"""TMX 语料：语言变体选择、缺语言对跳过、安全校验与 API 白名单。

TMX 固定装置在测试内现场构造，不向仓库添加二进制样例。
"""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile

from app.api import rag as rag_api
from app.utils import file_parser
from app.utils.file_parser import CorpusParseError, parse_corpus_bytes

_CN = "你好"
_EN = "Hello"


def build_tmx(
    units: list[list[tuple[str, str]]],
    *,
    srclang: str | None = "zh-CN",
) -> bytes:
    """现场拼一个最小 TMX：``units`` 是每个 ``<tu>`` 的 ``(xml:lang, text)`` 列表。"""
    srclang_attr = f' srclang="{srclang}"' if srclang else ""
    header = f'<header segtype="sentence" adminlang="en"{srclang_attr}/>'
    body = "".join(
        f'<tu tuid="{index}">'
        + "".join(
            f'<tuv xml:lang="{lang}"><seg>{text}</seg></tuv>' for lang, text in variants
        )
        + "</tu>"
        for index, variants in enumerate(units, 1)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<tmx version="1.4">{header}<body>{body}</body></tmx>'
    ).encode()


def _settings(**overrides):
    values = {
        "upload_max_bytes": 1024 * 1024,
        "upload_max_rows": 200000,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _upload(raw: bytes, filename: str) -> UploadFile:
    return UploadFile(
        file=BytesIO(raw),
        filename=filename,
        headers=Headers({"content-type": "application/xml"}),
    )


def test_tmx_selects_source_and_target_variants():
    raw = build_tmx(
        [
            [("zh-CN", _CN), ("en-US", _EN)],
            [("zh-CN", "再见"), ("en-US", "Goodbye")],
        ]
    )

    assert parse_corpus_bytes(raw, "memory.tmx") == [
        {"source": _CN, "target": _EN},
        {"source": "再见", "target": "Goodbye"},
    ]


def test_tmx_skips_units_without_a_usable_pair():
    raw = build_tmx(
        [
            [("zh-CN", _CN), ("en-US", _EN)],
            [("zh-CN", "只有中文")],
            [("zh-CN", "空译文"), ("en-US", "   ")],
            [("en-US", "One"), ("en-GB", "Two")],
            [("ja", "こんにちは"), ("ja", "こんばんは")],
        ]
    )

    assert parse_corpus_bytes(raw, "memory.tmx") == [{"source": _CN, "target": _EN}]


def test_tmx_skips_units_that_do_not_match_the_expected_language_pair():
    raw = build_tmx([[("zh-CN", "剑"), ("en-US", "Sword")]])

    assert parse_corpus_bytes(raw, "memory.tmx", source_lang="zh", target_lang="ja") == []
    assert parse_corpus_bytes(raw, "memory.tmx", source_lang="ko") == []
    assert parse_corpus_bytes(raw, "memory.tmx", source_lang="zh", target_lang="en") == [
        {"source": "剑", "target": "Sword"}
    ]


def test_tmx_honours_explicit_language_pair():
    raw = build_tmx([[("zh-CN", "剑"), ("ja", "剣"), ("en", "Sword")]])

    assert parse_corpus_bytes(raw, "memory.tmx", source_lang="zh", target_lang="en") == [
        {"source": "剑", "target": "Sword"}
    ]
    # 未提供语言对时回退到文档顺序，仍能导入而不是失败。
    assert parse_corpus_bytes(raw, "memory.tmx") == [{"source": "剑", "target": "剣"}]


def test_tmx_matches_underscore_and_region_language_codes():
    raw = build_tmx([[("zh_CN", _CN), ("en_US", _EN)]], srclang=None)

    assert parse_corpus_bytes(raw, "memory.tmx") == [{"source": _CN, "target": _EN}]


def test_tmx_without_srclang_falls_back_to_document_order():
    raw = build_tmx([[("en-US", _EN), ("zh-CN", _CN)]], srclang=None)

    assert parse_corpus_bytes(raw, "memory.tmx") == [{"source": _EN, "target": _CN}]


def test_tmx_without_any_usable_pair_returns_empty_list():
    raw = build_tmx([[("zh-CN", _CN)], [("en-US", _EN)]])

    assert parse_corpus_bytes(raw, "memory.tmx") == []


def test_tmx_inline_codes_and_escaped_markup_survive():
    raw = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<tmx version="1.4"><header srclang="zh-CN"/>'
        '<body><tu tuid="1">'
        '<tuv xml:lang="zh-CN"><seg>&lt;color=red&gt;开始'
        '<ph equiv-text="{0}"/>&lt;/color&gt;</seg></tuv>'
        '<tuv xml:lang="en-US"><seg>&lt;color=red&gt;Start'
        '<ph equiv-text="{0}"/>&lt;/color&gt;</seg></tuv>'
        "</tu></body></tmx>"
    ).encode()

    rows = parse_corpus_bytes(raw, "memory.tmx")

    assert rows == [
        {"source": "<color=red>开始{0}</color>", "target": "<color=red>Start{0}</color>"}
    ]


def test_tmx_malformed_payloads_raise_clear_errors(monkeypatch):
    with pytest.raises(CorpusParseError, match="无法解析"):
        parse_corpus_bytes(b"<tmx><body>", "memory.tmx")

    with pytest.raises(CorpusParseError, match="DOCTYPE"):
        parse_corpus_bytes(
            b'<?xml version="1.0"?><!DOCTYPE tmx [<!ENTITY e "x">]><tmx><body/></tmx>',
            "memory.tmx",
        )

    monkeypatch.setattr(file_parser.get_settings(), "upload_max_bytes", 16)
    with pytest.raises(CorpusParseError, match="过大"):
        parse_corpus_bytes(build_tmx([[("zh-CN", _CN), ("en-US", _EN)]]), "memory.tmx")


def test_tmx_suffix_registered_in_parser_and_api_allowlist():
    assert ".tmx" in rag_api._ALLOWED_SUFFIX

    with pytest.raises(CorpusParseError) as excinfo:
        parse_corpus_bytes(b"x", "memory.tmz")

    assert ".tmx" in str(excinfo.value)


@pytest.mark.asyncio
async def test_corpus_upload_accepts_tmx_and_threads_language_pair():
    raw = build_tmx([[("zh-CN", "剑"), ("ja", "剣"), ("en", "Sword")]])

    filename, entries = await rag_api._read_corpus_upload(
        _upload(raw, "memory.tmx"),
        _settings(),
        source_lang="zh",
        target_lang="en",
    )

    assert filename == "memory.tmx"
    assert [(entry.source, entry.target) for entry in entries] == [("剑", "Sword")]

    with pytest.raises(HTTPException) as excinfo:
        await rag_api._read_corpus_upload(_upload(b"x", "memory.tmz"), _settings())

    assert excinfo.value.status_code == 400
    assert ".tmx" in excinfo.value.detail


@pytest.mark.parametrize("xmlns", ["", ' xmlns="urn:tmx:example"'])
def test_tmx_only_imports_segments_never_tuv_notes_or_properties(xmlns):
    raw = f"""<tmx{xmlns}><header srclang="zh"/><body>
        <tu>
          <tuv xml:lang="zh"><prop type="project">Private project</prop>
            <seg>奖励 <ph equiv-text="{{n}}"/></seg>
          </tuv>
          <tuv xml:lang="en"><note>Do not publish</note><seg>Reward <ph equiv-text="{{n}}"/></seg></tuv>
        </tu>
        <tu><tuv xml:lang="zh"><seg>月</seg></tuv><tuv xml:lang="en"><note>Old</note><seg/></tuv></tu>
        <tu><tuv xml:lang="zh"><prop type="owner">Hidden</prop></tuv><tuv xml:lang="en"><seg>Old</seg></tuv></tu>
    </body></tmx>""".encode()
    assert parse_corpus_bytes(raw, "notes.tmx") == [{"source": "奖励 {n}", "target": "Reward {n}"}]


def test_tmx_resolves_per_unit_or_universal_source_before_falling_back_to_document_order():
    data = b"""<tmx><header srclang="*all*"/><body>
        <tu srclang="en"><tuv xml:lang="de"><seg>Mond</seg></tuv><tuv xml:lang="en"><seg>Moon</seg></tuv></tu>
        <tu srclang="DE"><tuv xml:lang="en"><seg>Star</seg></tuv><tuv xml:lang="de"><seg>Stern</seg></tuv></tu>
        <tu><tuv xml:lang="de"><seg>Himmel</seg></tuv><tuv xml:lang="en"><seg>Sky</seg></tuv></tu>
    </body></tmx>"""
    assert parse_corpus_bytes(data, "memory.tmx") == [
        {"source": "Moon", "target": "Mond"}, {"source": "Stern", "target": "Star"},
        {"source": "Himmel", "target": "Sky"},
    ]
    assert parse_corpus_bytes(data, "memory.tmx", source_lang="en", target_lang="de") == [
        {"source": "Moon", "target": "Mond"}, {"source": "Star", "target": "Stern"},
        {"source": "Sky", "target": "Himmel"},
    ]
    assert parse_corpus_bytes(data.replace(b"*all*", b"en"), "memory.tmx")[1]["source"] == "Stern"


def test_tmx_fallback_prefers_a_different_language_and_never_guesses_another_region():
    data = build_tmx([
        [("en-GB", "Colour"), ("en-US", "Color"), ("fr", "Couleur")],
        [("en-GB", "Honour"), ("en-US", "Honor")],
    ], srclang="en-GB")
    assert parse_corpus_bytes(data, "example.tmx") == [{"source": "Colour", "target": "Couleur"}]
    assert parse_corpus_bytes(data, "example.tmx", source_lang="en-GB", target_lang="en-US") == [
        {"source": "Colour", "target": "Color"}, {"source": "Honour", "target": "Honor"},
    ]


@pytest.mark.parametrize("container", [
    "<not-tmx><body>{unit}</body></not-tmx>", "<tmx><header>{unit}</header></tmx>",
    "<tmx><body>{unit}</body><body>{unit}</body></tmx>",
])
def test_tmx_rejects_unrelated_xml_or_ambiguous_bodies(container):
    unit = '<tu><tuv lang="en"><seg>Moon</seg></tuv><tuv lang="de"><seg>Mond</seg></tuv></tu>'
    with pytest.raises(CorpusParseError):
        parse_corpus_bytes(container.format(unit=unit).encode(), "wrong.tmx")


def test_tmx_does_not_import_header_examples_or_concatenate_multiple_segments():
    unit = '<tu><tuv lang="en"><seg>Moon</seg></tuv><tuv lang="de"><seg>Mond</seg></tuv></tu>'
    raw = f'<tmx><header>{unit}</header><body>{unit}</body></tmx>'
    assert parse_corpus_bytes(raw.encode(), "example.tmx") == [{"source": "Moon", "target": "Mond"}]
    malformed = unit.replace("<seg>Mond</seg>", "<seg>Mond</seg><seg>Stern</seg>")
    with pytest.raises(CorpusParseError):
        parse_corpus_bytes(f"<tmx><body>{malformed}</body></tmx>".encode(), "malformed.tmx")
