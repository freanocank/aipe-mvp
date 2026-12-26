"""Bound optional reference reads without changing corpus-ingestion retries."""
from __future__ import annotations

import asyncio
import logging
import time
from functools import wraps

from httpx import ReadError, RemoteProtocolError
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from app.errors import TranslationError

logger = logging.getLogger(__name__)


async def query_points_with_retry(client: AsyncQdrantClient, **query) -> models.QueryResponse:
    """Retry one interrupted read inside the caller's original deadline, reusing the vectors."""
    try:
        return await client.query_points(**query)
    except (ResponseHandlingException, ReadError, RemoteProtocolError) as exc:
        cause = exc.source if isinstance(exc, ResponseHandlingException) else exc
        if not isinstance(cause, (RemoteProtocolError, ReadError)):
            raise
        logger.info("Qdrant 查询传输中断，重试一次 type=%s", type(cause).__name__)
    # Give a concurrent failure or cancellation a chance to stop the retry.
    await asyncio.sleep(0)
    return await client.query_points(**query)


def bounded_search(method):
    @wraps(method)
    async def wrapped(self, *args, **kwargs):
        key = (method.__name__, kwargs.get("collection") or getattr(self, "collection", ""))
        retries = getattr(self, "_search_retry_after", None)
        if retries is None:
            self._search_retry_after = retries = {}
        if time.monotonic() < retries.get(key, 0):
            raise TranslationError("参考资料服务暂时不可用，请稍后重试")
        try:
            async with asyncio.timeout(getattr(self.settings, "rag_search_timeout", 8.0)):
                return await method(self, *args, **kwargs)
        except TimeoutError as exc:
            retries[key] = time.monotonic() + 30
            raise TranslationError("参考资料检索超时，本次未取得参考资料") from exc
    return wrapped
