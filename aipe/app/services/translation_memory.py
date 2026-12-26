"""Translation-memory exact-match resolution for translation pipelines."""

from __future__ import annotations

import logging

from qdrant_client.http.exceptions import ApiException

from app.errors import TranslationError
from app.schemas.rag import RAGSearchResult
from app.schemas.translate import TranslationResult
from app.services.language_prompts import prompt_line
from app.services.rag_service import RAGService
from app.services.style_guide_service import ContentType
from app.services.translation_output import valid_translation

logger = logging.getLogger(__name__)


class TMExactMatchResolver:
    """Resolve exact TM hits with a batched fallback for invalid candidates."""

    def __init__(self, rag_svc: RAGService):
        self.rag_svc = rag_svc

    async def resolve_many(
        self,
        sources: list[str],
        *,
        collection: str | None,
        content_type: ContentType | None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        protected_tokens: list[list[str]] | None = None,
        tag_rules: tuple[str, ...] = (),
    ) -> list[TranslationResult | None]:
        if not sources:
            return []
        if protected_tokens is not None and len(protected_tokens) != len(sources):
            raise ValueError("protected_tokens 长度必须与 sources 一致")

        async def lookup(keys: list[str], limit: int) -> dict[str, list[RAGSearchResult]]:
            try:
                return await self.rag_svc.find_exact_source_matches_many(
                    keys, collection=collection, top_k=limit,
                    source_lang=source_lang, target_lang=target_lang,
                )
            except (ApiException, TranslationError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("TM 精确匹配查询失败，降级为常规翻译: %s", type(exc).__name__)
                return {}

        def choose(index: int, matches: list[RAGSearchResult]) -> TranslationResult | None:
            source = sources[index]
            tokens = protected_tokens[index] if protected_tokens else None
            for match in matches:
                if match.source == source and valid_translation(match.target, tokens, source=source, tag_rules=tag_rules):
                    return _exact_result(source, match, content_type)
            return None

        # 正常命中只读首条。只有首条损坏的原文才合并补查，且各行独立校验。
        primary = await lookup(sources, 1)
        results = [choose(i, primary.get(s, [])) for i, s in enumerate(sources)]
        retry = [i for i, row in enumerate(results) if row is None and primary.get(sources[i])]
        if retry:
            alternatives = await lookup(list(dict.fromkeys(sources[i] for i in retry)), 32)
            for i in retry:
                results[i] = choose(i, alternatives.get(sources[i], []))
        return results


def merge_exact_results(
    exact_results: list[TranslationResult | None],
    generated_results: list[TranslationResult],
) -> list[TranslationResult]:
    """Overlay exact TM results without changing source positions or context size."""
    if len(exact_results) != len(generated_results):
        raise ValueError(
            "TM 精确匹配结果与生成结果长度不一致: "
            f"{len(exact_results)} != {len(generated_results)}"
        )
    return [
        exact if exact is not None else generated
        for exact, generated in zip(exact_results, generated_results, strict=True)
    ]


def format_locked_tm_section(exact_results: list[TranslationResult | None]) -> str | None:
    """Render exact hits as immutable context for group/dialog prompts."""
    lines = [
        f'{index}. 「{prompt_line(result.source)}」 → "{prompt_line(result.translation)}"'
        for index, result in enumerate(exact_results, 1)
        if result is not None
    ]
    if not lines:
        return None
    if any(row and not row.tm_exact_match_used for row in exact_results):
        return (
            "## 已锁定译文（断点续传或精确 TM 命中）\n"
            "以下译文已确认。请原样保留并输出全部编号，其余行参考这些译文保持术语和语气一致。\n"
            + "\n".join(lines)
        )
    return (
        "## 已锁定 TM 译文（必须原样保留；同时作为未命中句的上下文）\n"
        "以下编号已经由精确 TM 命中。仍需输出全部编号；这些行的译文必须原样复制，"
        "并用它们帮助理解未命中句的上下文：\n"
        + "\n".join(lines)
    )


def _exact_result(
    source: str,
    match: RAGSearchResult,
    content_type: ContentType | None,
) -> TranslationResult:
    reference = {
        "source": match.source,
        "target": match.target,
        "score": round(match.score, 4),
    }
    if match.context:
        reference["context"] = match.context
    if match.status:
        reference["status"] = match.status
    return TranslationResult(
        source=source,
        translation=match.target,
        translation_reason=(
            "TM_EXACT_MATCH: source 与 TM 语料完全一致，直接采用最高优先级 TM target，跳过 AI 翻译。"
        ),
        status="success",
        content_type=content_type.value if content_type is not None else None,
        rag_references=[reference],
        tm_exact_match_used=True,
        tm_exact_match_source=match.source,
        tm_exact_match_target=match.target,
        tm_exact_match_status=match.status,
        tm_exact_match_score=match.score,
    )


__all__ = ["TMExactMatchResolver", "format_locked_tm_section", "merge_exact_results"]
