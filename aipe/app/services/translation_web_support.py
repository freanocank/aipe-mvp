from __future__ import annotations

import logging

import httpx
from openai import OpenAIError

from app.errors import TranslationError
from app.schemas.rag import RAGSearchResult
from app.schemas.terminology import TermEntry
from app.schemas.web_search import WebSearchResult
from app.services.rag_service import RAGDiagnostics

logger = logging.getLogger(__name__)


class TranslationWebSupport:
    def _web_search_active(self, enable_web_search: bool) -> bool:
        return (
            enable_web_search
            and self.web_search_svc is not None
            and getattr(self.web_search_svc, "enabled", False)
        )

    @staticmethod
    def _should_trigger_web_search(
        *,
        term_count: int,
        dense_top1: float | None,
        sparse_hits: int,
        dense_threshold: float,
    ) -> bool:
        if term_count > 0 or sparse_hits > 0:
            return False
        score = dense_top1 if dense_top1 is not None else 0.0
        return score < dense_threshold

    async def _maybe_web_search(
        self,
        query: str,
        *,
        term_matches: list[TermEntry],
        diag: RAGDiagnostics,
        enable_web_search: bool,
        user_threshold: float | None,
        enable_vision: bool = True,
        web_search_prefix: str | None = None,
        vision_system_prompt: str | None = None,
    ) -> tuple[list[WebSearchResult], bool]:
        if not self._web_search_active(enable_web_search):
            return [], False
        threshold = (
            user_threshold
            if user_threshold is not None
            else self.default_web_search_dense_threshold
        )
        if not self._should_trigger_web_search(
            term_count=len(term_matches),
            dense_top1=diag.dense_top1,
            sparse_hits=diag.sparse_hits,
            dense_threshold=threshold,
        ):
            return [], False
        logger.info(
            "web_search trigger chars=%d dense_top1=%s sparse_hits=%d",
            len(query),
            diag.dense_top1,
            diag.sparse_hits,
        )
        try:
            references = await self.web_search_svc.search(
                query,
                prefix=web_search_prefix,
            )
        except (OSError, RuntimeError, ValueError, httpx.HTTPError, OpenAIError, TranslationError) as exc:
            logger.warning("web search 异常，降级为空参考: %s", type(exc).__name__)
            references = []

        if enable_vision and references and self.vision_svc:
            first = references[0]
            if first.image_url and first.image_analysis is None:
                try:
                    analysis = await self.vision_svc.analyze_image(
                        first.image_url,
                        system_prompt=vision_system_prompt,
                    )
                except (OSError, RuntimeError, ValueError, httpx.HTTPError, OpenAIError, TranslationError) as exc:
                    logger.warning("配图分析失败，保留文本参考: %s", type(exc).__name__)
                    analysis = None
                if analysis:
                    references[0] = first.model_copy(update={"image_analysis": analysis})
        return references, True

    @staticmethod
    def _term_used_view(term_matches: list[TermEntry]) -> list[dict]:
        output: list[dict] = []
        for entry in term_matches:
            item = {"source": entry.source, "target": entry.target}
            if entry.category:
                item["category"] = entry.category
            if entry.table:
                item["table"] = entry.table
            if entry.notes:
                item["notes"] = entry.notes
            output.append(item)
        return output

    @staticmethod
    def _refs_view(references: list[RAGSearchResult]) -> list[dict] | None:
        if not references:
            return None
        output: list[dict] = []
        for reference in references:
            item = {
                "source": reference.source,
                "target": reference.target,
                "score": round(reference.score, 4),
            }
            if reference.context:
                item["context"] = reference.context
            if reference.status:
                item["status"] = reference.status
            output.append(item)
        return output

    @staticmethod
    def _web_view(references: list[WebSearchResult] | None) -> list[dict] | None:
        if not references:
            return None
        return [reference.model_dump() for reference in references]
