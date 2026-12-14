"""Bound optional reference reads without changing corpus-ingestion retries."""
from __future__ import annotations

import asyncio
import time
from functools import wraps

from app.errors import TranslationError


def bounded_search(method):
    @wraps(method)
    async def wrapped(self, *args, **kwargs):
        key = (method.__name__, kwargs.get("collection") or getattr(self, "collection", ""))
        retries = getattr(self, "_search_retry_after", {})
        if time.monotonic() < retries.get(key, 0):
            raise TranslationError("参考资料服务暂时不可用，请稍后重试")
        try:
            async with asyncio.timeout(getattr(self.settings, "rag_search_timeout", 8.0)):
                return await method(self, *args, **kwargs)
        except TimeoutError as exc:
            retries[key] = time.monotonic() + 30
            self._search_retry_after = retries
            raise TranslationError("参考资料检索超时，本次未取得参考资料") from exc
    return wrapped
