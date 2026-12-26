"""风格指南识图：把 docx 内嵌图片交给多模态模型（MVP 2.0 T10）。

会议结论：Eric 认可"增加这个功能，尝试一下效果"，并接受"纯图片参考的未必能实现"。
docx 里的图片没有 URL，所以必须走 data URL；失败一律静默降级返回 None，
不能因为某张图读不出来就让整份风格指南上传失败。
"""

from __future__ import annotations

import base64

import pytest

from app.config import Settings
from app.services.vision_service import _STYLE_GUIDE_USER_PROMPT, VisionService


class FakeCompletions:
    def __init__(self, content: str | None) -> None:
        self.content = content
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)

        class _Message:
            content = self.content

        class _Choice:
            message = _Message()

        class _Response:
            choices = (_Choice(),)
            usage = None

        return _Response()


class FakeClient:
    def __init__(self, content: str | None = "1. 界面文本用 sentence case") -> None:
        self.completions = FakeCompletions(content)
        self.chat = self


def _service(content: str | None = "识别结果") -> tuple[VisionService, FakeClient]:
    service = VisionService(Settings(_env_file=None, llm_api_key="test-key"))
    client = FakeClient(content)
    service._client = client  # type: ignore[assignment]
    return service, client


@pytest.mark.asyncio
async def test_embedded_image_is_sent_as_a_data_url():
    service, client = _service()

    result = await service.analyze_image_bytes(b"\x89PNG\r\n\x1a\nfake", mime="image/png")

    assert result == "识别结果"
    call = client.completions.calls[0]
    image_part = call["messages"][1]["content"][1]
    expected = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    assert image_part["image_url"]["url"] == f"data:image/png;base64,{expected}"


@pytest.mark.asyncio
async def test_style_guide_uses_its_own_prompt_not_the_web_search_one():
    service, client = _service()

    await service.analyze_image_bytes(b"png")

    call = client.completions.calls[0]
    assert call["messages"][1]["content"][0]["text"] == _STYLE_GUIDE_USER_PROMPT
    # 联网搜索的提示词说的是"网络搜索结果"，用在风格指南上是错的。
    assert "网络搜索" not in call["messages"][0]["content"]


@pytest.mark.asyncio
async def test_empty_image_is_not_sent_to_the_model():
    service, client = _service()

    assert await service.analyze_image_bytes(b"") is None
    assert client.completions.calls == []


@pytest.mark.asyncio
async def test_vision_failure_degrades_to_none_instead_of_raising():
    """某张图读不出来不能让整份风格指南上传失败。"""

    service, _ = _service()
    service._client = None  # type: ignore[assignment]

    assert await service.analyze_image_bytes(b"png") is None


@pytest.mark.asyncio
async def test_repeated_images_hit_the_cache():
    service, client = _service()

    first = await service.analyze_image_bytes(b"same-bytes")
    second = await service.analyze_image_bytes(b"same-bytes")

    assert first == second == "识别结果"
    assert len(client.completions.calls) == 1


# ---------- docx 内嵌图片提取 ----------


def _docx_with_media(media: dict[str, bytes]) -> bytes:
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<w:document/>")
        for name, payload in media.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


def test_extract_docx_images_returns_media_in_order():
    from app.utils.file_parser import extract_docx_images

    raw = _docx_with_media(
        {
            "word/media/image1.png": b"PNG-one",
            "word/media/image2.jpeg": b"JPEG-two",
            "word/media/notes.txt": b"not an image",
        }
    )

    images = extract_docx_images(raw)

    assert [mime for mime, _ in images] == ["image/png", "image/jpeg"]
    assert images[0][1] == b"PNG-one"


def test_extract_docx_images_is_bounded_in_count_and_size():
    from app.utils.file_parser import extract_docx_images

    many = {f"word/media/image{i}.png": b"x" for i in range(20)}
    assert len(extract_docx_images(_docx_with_media(many), max_images=3)) == 3

    huge = _docx_with_media({"word/media/image1.png": b"y" * 64})
    assert extract_docx_images(huge, max_image_bytes=16) == []


def test_extract_docx_images_tolerates_a_non_zip_payload():
    from app.utils.file_parser import extract_docx_images

    assert extract_docx_images(b"definitely not a zip") == []


@pytest.mark.asyncio
async def test_upload_route_survives_a_docx_with_unreadable_images(monkeypatch):
    """识图是增强能力：图读不出来也不能让风格指南上传失败。"""

    from app.api import style_guide as style_guide_api

    async def exploding(self, data, *, mime="image/png", system_prompt=None, user_prompt=None):
        raise RuntimeError("vision gateway down")

    monkeypatch.setattr(style_guide_api.VisionService, "analyze_image_bytes", exploding)

    raw = _docx_with_media({"word/media/image1.png": b"PNG"})
    notes = await style_guide_api._describe_embedded_images(raw, "guide.docx")

    assert notes == ""
