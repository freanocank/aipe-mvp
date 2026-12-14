from __future__ import annotations

import logging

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
            "web_search trigger query=%r dense_top1=%s sparse_hits=%d",
            query[:30],
            diag.dense_top1,
            diag.sparse_hits,
        )
        try:
            references = await self.web_search_svc.search(
                query,
                prefix=web_search_prefix,
            )
        except Exception as exc:
            logger.warning("web search 异常，降级为空参考: %s", exc)
            references = []

        if enable_vision and references and self.vision_svc:
            first = references[0]
            if first.image_url and first.image_analysis is None:
                analysis = await self.vision_svc.analyze_image(
                    first.image_url,
                    system_prompt=vision_system_prompt,
                )
                if analysis:
                    references[0] = first.model_copy(update={"image_analysis": analysis})
        return references, True

    async def _group_web_search(
        self,
        cleaned: list[str],
        *,
        template_hint: str,
        term_matches: list[TermEntry],
        enable_rag: bool,
        rag_threshold: float | None,
        rag_collection: str | None,
        enable_web_search: bool,
        user_threshold: float | None,
        enable_vision: bool = True,
        web_search_prefix: str | None = None,
        vision_system_prompt: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> tuple[list[WebSearchResult], bool]:
        if not self._web_search_active(enable_web_search) or not enable_rag:
            return [], False

        representative_query = template_hint if template_hint else cleaned[0]
        try:
            _, diagnostics = await self.rag_svc.search_with_diagnostics(
                representative_query,
                threshold=rag_threshold,
                top_k=1,
                collection=rag_collection,
                source_lang=source_lang,
                target_lang=target_lang,
            )
        except Exception as exc:
            logger.warning("整组 RAG 诊断查询失败，跳过 web search: %s", exc)
            return [], False

        return await self._maybe_web_search(
            representative_query,
            term_matches=term_matches,
            diag=diagnostics,
            enable_web_search=enable_web_search,
            user_threshold=user_threshold,
            enable_vision=enable_vision,
            web_search_prefix=web_search_prefix,
            vision_system_prompt=vision_system_prompt,
        )

    @staticmethod
    def _term_used_view(term_matches: list[TermEntry]) -> list[dict]:
        output: list[dict] = []
        for entry in term_matches:
            item = {"source": entry.source, "target": entry.target}
            if entry.category:
                item["category"] = entry.category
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
            if reference.status:
                item["status"] = reference.status
            output.append(item)
        return output

    @staticmethod
    def _web_view(references: list[WebSearchResult] | None) -> list[dict] | None:
        if not references:
            return None
        return [reference.model_dump() for reference in references]
