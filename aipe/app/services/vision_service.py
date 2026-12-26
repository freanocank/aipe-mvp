"""图片视觉分析服务：用多模态 LLM 分析 Web 搜索配图，提取对翻译有用的信息。

模型与主 LLM 同源：``VISION_MODEL`` 未显式设置时回落到 ``llm_model``，base_url / api_key
也复用 ``llm_*``。三者同源才不会出现「模型名与网关不匹配」的必失败请求（缺口 5.7）。
网关错误或无效响应降级为 None。
内置按图片 URL + system prompt 的进程内内存缓存。
"""

from __future__ import annotations

import base64
import logging
import time

from openai import AsyncOpenAI, OpenAIError

from app.config import Settings

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "你是《燕云十六声》游戏本地化团队的视觉分析助手，专门从图片中提取对汉译英工作有帮助的信息。"
)

_USER_PROMPT = (
    "这张图片来自围绕游戏内容的网络搜索结果。请仔细分析图片，按以下顺序提取翻译参考信息：\n\n"
    "1. **游戏专有名词**：人物名、地名、门派名、功法名、道具名、称号等（直接列出原文）\n"
    "2. **可见文字**：界面文本、技能名、任务名、物品描述、对话文字等\n"
    "3. **视觉风格与场景**：画面风格（如：水墨、写实、Q版）、场景类型（如：江湖、皇宫、战场）、氛围（如：庄重、诙谐）\n\n"
    "要求：用简洁的中文输出，每类信息一行。专有名词尽量直接引用，不要解释。"
    "若图片与游戏内容明显无关或无法辨认，请一句话说明。"
)


_STYLE_GUIDE_SYSTEM_PROMPT = (
    "你是本地化团队的视觉助手。图片来自客户提供的风格指南（Style Guide）。"
)


_STYLE_GUIDE_USER_PROMPT = (
    "这张图片来自风格指南文档。请提取其中对翻译与本地化有约束力的信息：\n\n"
    "1. **界面/术语示例**：图中出现的原文与译文对照、术语写法、大小写与标点用法\n"
    "2. **格式规则**：字数限制、换行、变量占位符、颜色码等截图里体现的规范\n"
    "3. **风格参考**：语气、排版或美术风格上的要求\n\n"
    "用简洁中文输出，每条一行。只写图里确实能看到的内容，看不清就说明无法辨认，不要推测。"
)


class VisionService:
    """多模态图片分析服务（单例）。"""

    def __init__(self, settings: Settings):
        # 视觉请求打的是 llm_base_url / llm_api_key，模型就必须跟着 llm_model：
        # VISION_MODEL 留空（默认）时回落到主 LLM，两者同源则永远自洽；
        # 只有显式设了 VISION_MODEL（例如换成同网关上的多模态模型）才以显式值为准。
        self.model = settings.vision_model or settings.llm_model
        self.provider = settings.llm_provider
        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key or "EMPTY",
            base_url=settings.llm_base_url,
            timeout=30.0,
            max_retries=0,
        )
        # 键含图片、system prompt 与 user prompt：同一张图在不同用途下结果不同。
        self._cache: dict[tuple[str, str, str], str] = {}

    async def analyze_image(
        self,
        image_url: str,
        *,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ) -> str | None:
        """分析图片，返回对翻译有用的文字描述。失败或图片 URL 为空时返回 None。"""
        if not image_url or not image_url.strip():
            return None

        cache_key = (image_url, (system_prompt or _SYSTEM_PROMPT), user_prompt or _USER_PROMPT)
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.debug("vision cache hit")
            return cached

        logger.info("vision analyze model=%s", self.model)
        started = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt or _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_prompt or _USER_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    },
                ],
                temperature=0.1,
                max_tokens=500,
            )
            result = (resp.choices[0].message.content or "").strip() or None
            usage = getattr(resp, "usage", None)
            logger.info(
                "provider_call_completed",
                extra={
                    "event": "provider_call_completed",
                    "provider": self.provider,
                    "model": self.model,
                    "operation": "vision_analyze",
                    "attempt": 1,
                    "upstream_status": 200,
                    "upstream_duration_ms": round(
                        (time.perf_counter() - started) * 1000,
                        3,
                    ),
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "total_tokens": getattr(usage, "total_tokens", None),
                },
            )
            if result:
                self._cache[cache_key] = result
                logger.info("vision done chars=%d", len(result))
            return result
        except (OpenAIError, OSError, RuntimeError, ValueError, AttributeError, IndexError, TypeError) as exc:
            logger.warning(
                "provider_call_completed",
                extra={
                    "event": "provider_call_completed",
                    "provider": self.provider,
                    "model": self.model,
                    "operation": "vision_analyze",
                    "attempt": 1,
                    "upstream_status": getattr(exc, "status_code", None),
                    "upstream_duration_ms": round(
                        (time.perf_counter() - started) * 1000,
                        3,
                    ),
                    "error_code": "provider_vision_failed",
                },
            )
            logger.warning("vision 分析失败 error_type=%s", type(exc).__name__)
            return None

    async def analyze_image_bytes(
        self,
        data: bytes,
        *,
        mime: str = "image/png",
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ) -> str | None:
        """分析内嵌图片（docx 里的图没有 URL，只能用 data URL 传给多模态模型）。"""

        if not data:
            return None
        encoded = base64.b64encode(data).decode("ascii")
        return await self.analyze_image(
            f"data:{mime};base64,{encoded}",
            system_prompt=system_prompt or _STYLE_GUIDE_SYSTEM_PROMPT,
            user_prompt=user_prompt or _STYLE_GUIDE_USER_PROMPT,
        )

    async def aclose(self) -> None:
        await self._client.close()


__all__ = ["VisionService"]
