"""LLM / Embedding 接口封装。

均走 OpenAI 兼容协议（chat.completions / embeddings），通过 ``base_url`` 接入
任意第三方网关或自建服务（如 Qwen3.6-plus、DashScope-兼容端点等）。
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from app._vendor.term_extraction.responses import ResponseValidationError, chat_content
from app.config import Settings
from app.errors import EmbeddingUnavailableError, TranslationError

logger = logging.getLogger(__name__)


Message = dict[str, str]


def _vectors(response: Any, count: int, dimensions: int | None) -> list[list[float]]:
    """Validate the complete response before returning any vectors for indexing."""
    items = getattr(response, "data", None)
    if not isinstance(items, list) or len(items) != count:
        raise TranslationError("Embedding 返回数量与输入不一致")
    vectors: dict[int, list[float]] = {}
    size = None
    for item in items:
        index = getattr(item, "index", None)
        if type(index) is not int or not 0 <= index < count or index in vectors:
            raise TranslationError("Embedding 返回序号重复、缺失或超出输入范围")
        vector = getattr(item, "embedding", None)
        if not isinstance(vector, list) or not vector:
            raise TranslationError("Embedding 未返回有效向量")
        if size is None:
            size = len(vector)
        if len(vector) != size or (dimensions is not None and size < dimensions):
            raise TranslationError("Embedding 返回向量维度不一致或小于指定维度")
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in vector):
            raise TranslationError("Embedding 包含非有限数值")
        # Gateways may ignore the requested Matryoshka dimensions.
        vectors[index] = vector[:dimensions]
    return [vectors[i] for i in range(count)]


class LLMService:
    """OpenAI 兼容协议的 LLM + Embedding 客户端。

    - ``translate``：调用 ``chat.completions``，内置指数退避重试与降级标记
    - ``embed`` / ``embed_batch``：调用 ``embeddings``，单条 / 批量
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.llm_model
        self.embedding_model = settings.embedding_model

        self._chat_client = AsyncOpenAI(
            api_key=settings.llm_api_key or "EMPTY",
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
            max_retries=0,  # 退避策略由本服务自管，避免 SDK 静默重试
        )

        # Embedding 服务可能与 LLM 走不同网关；未配置时复用 LLM 的网关。
        self._embed_client = AsyncOpenAI(
            api_key=settings.embedding_api_key or settings.llm_api_key or "EMPTY",
            base_url=settings.embedding_base_url or settings.llm_base_url,
            timeout=settings.embedding_timeout,
            max_retries=0,
        )

    def _log_provider_attempt(
        self,
        *,
        operation: str,
        model: str,
        attempt: int,
        started: float,
        upstream_status: int | None,
        error_code: str | None = None,
        response: Any | None = None,
    ) -> None:
        usage = getattr(response, "usage", None)
        logger.log(
            logging.WARNING if error_code else logging.INFO,
            "provider_call_completed",
            extra={
                "event": "provider_call_completed",
                "provider": self.settings.llm_provider,
                "model": model,
                "operation": operation,
                "attempt": attempt,
                "upstream_status": upstream_status,
                "upstream_duration_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
                "error_code": error_code,
                "input_tokens": getattr(usage, "prompt_tokens", None),
                "output_tokens": getattr(usage, "completion_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
            },
        )

    # ---------- chat / translate ----------

    async def translate(
        self,
        prompt: str | list[Message],
        *,
        temperature: float | None = None,
        max_retries: int | None = None,
        json_output: bool = False,
    ) -> str:
        """调用 chat.completions 生成译文。

        ``prompt`` 支持字符串（自动包装为 user 消息）或完整 messages 列表。
        失败时按 5.5.2 节策略：429 指数退避（1→32s，最多 N 次），5xx 等待 2s 重试，
        最终连续失败抛出 ``TranslationError``，上层负责标记 ``[ERROR: AI_FAIL]``。
        """
        messages = self._coerce_messages(prompt)
        retries = max_retries if max_retries is not None else self.settings.llm_max_retries
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
        }

        try:
            content = await self._call_provider(
                operation="translate",
                model=self.model,
                max_attempts=retries,
                request=lambda: self._create_completion(params, json_output=json_output),
                validate=chat_content,
            )
        except ResponseValidationError as exc:
            if json_output:
                # The terminology workbench owns its bounded validation retries.
                return ""
            raise TranslationError("模型未返回完整有效的译文") from exc
        return content.strip()

    async def _call_provider[T](
        self,
        *,
        operation: str,
        model: str,
        max_attempts: int,
        request: Callable[[], Awaitable[Any]],
        validate: Callable[[Any], T],
    ) -> T:
        """Keep the historical positive attempt cap. Zero disables retries only."""
        max_attempts = max(1, max_attempts)
        label = "Embedding" if operation == "embed_batch" else "LLM"
        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            try:
                response = await request()
                result = validate(response)
            except (ResponseValidationError, TranslationError):
                self._log_provider_attempt(
                    operation=operation, model=model, attempt=attempt, started=started,
                    upstream_status=200, error_code="provider_invalid_response",
                )
                raise
            except APIError as exc:
                status = getattr(exc, "status_code", None)
                limited = isinstance(exc, RateLimitError) or status == 429
                if limited:
                    code = "provider_rate_limited"
                elif isinstance(exc, APITimeoutError):
                    code = "provider_timeout"
                elif isinstance(exc, APIConnectionError):
                    code = "provider_connection_error"
                elif isinstance(exc, APIStatusError):
                    code = "provider_http_error"
                else:
                    code = "provider_api_error"
                self._log_provider_attempt(
                    operation=operation, model=model, attempt=attempt, started=started,
                    upstream_status=status, error_code=code,
                )
                # Gateway error bodies can include customer text or credentials.
                if limited and "InvalidParameter" in str(exc):
                    raise TranslationError(f"[ERROR: AI_FAIL] {label} 参数错误") from exc
                if status is not None and not limited and not 500 <= status < 600:
                    raise TranslationError(f"[ERROR: AI_FAIL] {label} HTTP {status}") from exc
                if attempt == max_attempts:
                    if operation == "embed_batch" and isinstance(exc, APIConnectionError):
                        raise EmbeddingUnavailableError(self._embedding_endpoint()) from exc
                    raise TranslationError(
                        f"[ERROR: AI_FAIL] {label} 尝试 {attempt} 次仍失败（{code}）"
                    ) from exc
                await asyncio.sleep(min(2 ** (attempt - 1), 32) if limited else 2)
            else:
                self._log_provider_attempt(
                    operation=operation, model=model, attempt=attempt, started=started,
                    upstream_status=200, response=response,
                )
                return result
        raise RuntimeError("请求尝试次数无效")

    async def _create_completion(self, params: dict, *, json_output: bool):
        create = self._chat_client.chat.completions.create
        model = self.model.lower()
        if not json_output or not (
            model in {"deepseek-flash", "deepseek-chat"} or model.startswith("deepseek-v4-")
        ):
            return await create(**params)
        try:
            return await create(
                **params,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
        except APIStatusError as exc:
            message = str(exc).lower()
            if exc.status_code not in (400, 404, 422) or not (
                "response_format" in message or "thinking" in message
            ):
                raise
            logger.info("Gateway rejected DeepSeek JSON options; using the workbench JSON prompt")
            return await create(**params)

    async def stream_chat(self, messages: list[Message]) -> AsyncIterator[str]:
        first_deadline = time.monotonic() + getattr(self.settings, "chat_first_token_timeout", 15.0)
        total_deadline = time.monotonic() + getattr(self.settings, "chat_total_timeout", 120.0)
        emitted = False
        generator = self._stream_chat_provider(messages)
        try:
            while True:
                deadline = min(total_deadline, time.monotonic() + getattr(self.settings, "chat_idle_timeout", 30.0)) if emitted else min(first_deadline, total_deadline)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                try:
                    chunk = await asyncio.wait_for(anext(generator), timeout=remaining)
                except StopAsyncIteration:
                    return
                emitted = True
                yield chunk
        except TimeoutError as exc:
            raise TranslationError("回复超时，请重试" if not emitted else "回复中断，请重试") from exc
        finally:
            await generator.aclose()

    async def _stream_chat_provider(self, messages: list[Message]) -> AsyncIterator[str]:
        max_attempts = min(max(self.settings.llm_max_retries, 1), 3)
        for attempt in range(1, max_attempts + 1):
            emitted = False
            stream = None
            started = time.perf_counter()
            try:
                stream = await self._chat_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.settings.llm_temperature,
                    stream=True,
                )
                async for event in stream:
                    content = event.choices[0].delta.content if event.choices else None
                    if isinstance(content, str) and content:
                        emitted = True
                        yield content
                if not emitted:
                    raise TranslationError("Chat Provider 未返回内容")
                self._log_provider_attempt(
                    operation="chat_stream",
                    model=self.model,
                    attempt=attempt,
                    started=started,
                    upstream_status=200,
                )
                return
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                error_code = (
                    "provider_rate_limited"
                    if isinstance(exc, RateLimitError)
                    else "provider_timeout"
                    if isinstance(exc, APITimeoutError)
                    else "provider_connection_error"
                )
                self._log_provider_attempt(
                    operation="chat_stream",
                    model=self.model,
                    attempt=attempt,
                    started=started,
                    upstream_status=429 if isinstance(exc, RateLimitError) else None,
                    error_code=error_code,
                )
                if emitted or attempt == max_attempts:
                    raise TranslationError("Chat Provider 暂时不可用") from exc
                await asyncio.sleep(min(2 ** (attempt - 1), 4))
            except APIStatusError as exc:
                self._log_provider_attempt(
                    operation="chat_stream",
                    model=self.model,
                    attempt=attempt,
                    started=started,
                    upstream_status=exc.status_code,
                    error_code="provider_http_error",
                )
                retryable = 500 <= exc.status_code < 600
                if emitted or not retryable or attempt == max_attempts:
                    raise TranslationError("Chat Provider 返回错误") from exc
                await asyncio.sleep(2)
            except APIError as exc:
                self._log_provider_attempt(
                    operation="chat_stream",
                    model=self.model,
                    attempt=attempt,
                    started=started,
                    upstream_status=None,
                    error_code="provider_api_error",
                )
                if emitted or attempt == max_attempts:
                    raise TranslationError("Chat Provider 调用失败") from exc
                await asyncio.sleep(2)
            except TranslationError:
                self._log_provider_attempt(
                    operation="chat_stream",
                    model=self.model,
                    attempt=attempt,
                    started=started,
                    upstream_status=200,
                    error_code="provider_empty_response",
                )
                raise
            finally:
                if stream is not None:
                    close = getattr(stream, "close", None) or getattr(stream, "aclose", None)
                    if close is not None:
                        with suppress(Exception):
                            await asyncio.wait_for(close(), timeout=2.0)

    @staticmethod
    def _coerce_messages(prompt: str | list[Message]) -> list[Message]:
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        return prompt

    # ---------- classify ----------

    async def classify(self, messages: list[Message]) -> str:
        """文本类型分类调用：低温度、短输出、单次尝试（分类是尽力而为）。"""
        started = time.perf_counter()
        try:
            resp = await self._chat_client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=20,
            )
            content = chat_content(resp).strip()
            self._log_provider_attempt(
                operation="classify",
                model=self.model,
                attempt=1,
                started=started,
                upstream_status=200,
                response=resp,
            )
            return content
        except (APIError, OSError, RuntimeError, ValueError, AttributeError, IndexError, TypeError) as exc:
            self._log_provider_attempt(
                operation="classify",
                model=self.model,
                attempt=1,
                started=started,
                upstream_status=getattr(exc, "status_code", None),
                error_code="provider_classification_failed",
            )
            logger.warning("文本分类 LLM 调用失败: %s", type(exc).__name__)
            return ""

    # ---------- embedding ----------

    async def embed(self, text: str) -> list[float]:
        """单条文本向量化。"""
        vectors = await self.embed_batch([text])
        return vectors[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """批量向量化，保持输入顺序与输出对齐。

        内置指数退避重试：timeout / rate-limit / 5xx / APIError 均会重试，
        与 ``translate`` 保持一致。
        """
        if not texts:
            return []

        dimensions = self.settings.embedding_dimensions
        extra = {"dimensions": dimensions} if dimensions is not None else {}
        return await self._call_provider(
            operation="embed_batch",
            model=self.embedding_model,
            max_attempts=self.settings.llm_max_retries,
            request=lambda: self._embed_client.embeddings.create(
                model=self.embedding_model, input=texts, **extra,
            ),
            validate=lambda response: _vectors(response, len(texts), dimensions),
        )

    def _embedding_endpoint(self) -> str:
        """返回可安全展示的 Embedding 服务地址（不含路径、认证信息或查询参数）。"""
        configured = self.settings.embedding_base_url or self.settings.llm_base_url
        if not configured:
            return "https://api.openai.com"
        try:
            parsed = urlsplit(configured)
            if parsed.scheme and parsed.hostname:
                host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
                port = f":{parsed.port}" if parsed.port is not None else ""
                return f"{parsed.scheme}://{host}{port}"
        except ValueError:
            pass
        return "<invalid EMBEDDING_BASE_URL>"

    # ---------- lifecycle ----------

    async def aclose(self) -> None:
        await self._chat_client.close()
        if self._embed_client is not self._chat_client:
            await self._embed_client.close()

    def describe(self) -> dict[str, Any]:
        return {
            "llm_model": self.model,
            "llm_base_url": str(self._chat_client.base_url) if self._chat_client.base_url else None,
            "embedding_model": self.embedding_model,
            "embedding_base_url": (
                str(self._embed_client.base_url) if self._embed_client.base_url else None
            ),
        }
