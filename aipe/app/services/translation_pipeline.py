"""翻译 Pipeline 编排：术语命中 → RAG → Prompt → LLM → 输出。

术语命中结果与 RAG 检索结果一同作为 Prompt 的参考段，由 LLM 结合语境决定是否采用，
避免占位符强替换带来的"硬翻译"。

提供两条调用路径：
- ``translate_single``：单句无状态端到端翻译（默认路径）
- ``translate_group``：整组并排翻译（结构高度相似的句子用同一目标语句式，保证一致性）
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace

from app.errors import TranslationError
from app.schemas.rag import RAGSearchResult
from app.schemas.terminology import TermEntry
from app.schemas.translate import TranslationResult
from app.schemas.web_search import WebSearchResult
from app.services.languages import (
    resolve_optional_language_pair,
    resolve_project_language_pair,
)
from app.services.llm_service import LLMService
from app.services.project_context_service import ProjectContextService
from app.services.project_service import ProjectResourceManager
from app.services.rag_library_service import resolve_collections
from app.services.rag_service import RAGDiagnostics, RAGService
from app.services.reference_corpus_service import ReferenceCorpusService
from app.services.style_guide_service import ContentType, StyleGuideService
from app.services.terminology_service import TerminologyService
from app.services.translation_memory import TMExactMatchResolver, merge_exact_results
from app.services.translation_output import (
    extract_image_analysis,
    parse_numbered_output,
    parse_numbered_output_positional,
    parse_single_llm_output,
)
from app.services.translation_prompts import (
    BASE_SYSTEM,
    base_system_for_project,
    build_dialog_messages,
    build_group_messages,
    build_single_messages,
)
from app.services.translation_web_support import TranslationWebSupport
from app.services.vision_service import VisionService
from app.services.web_search_service import WebSearchService
from app.utils.cluster import common_template_repr

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ProjectContext:
    terminology_svc: TerminologyService
    style_guide_svc: StyleGuideService
    # 一次检索要查哪些 collection（去重、保持用户在项目里勾选的顺序）。项目可以订阅
    # 多个具名语料库，所以这里不再是一个库名；空元组 = 这次不要 RAG 参考。
    rag_collections: tuple[str, ...]
    base_system: str
    source_lang: str
    target_lang: str
    web_search_prefix: str | None
    allow_web_search: bool
    vision_system_prompt: str | None
    context_svc: ProjectContextService | None
    reference_collection: str | None
    reference_config: dict


class TranslationPipeline(TranslationWebSupport):
    """翻译流水线。``translate_single`` / ``translate_group`` 都是无状态端到端调用。"""

    def __init__(
        self,
        terminology_svc: TerminologyService,
        rag_svc: RAGService,
        style_guide_svc: StyleGuideService,
        llm_svc: LLMService,
        web_search_svc: WebSearchService | None = None,
        web_search_dense_threshold: float = 0.6,
        vision_svc: VisionService | None = None,
        project_resources: ProjectResourceManager | None = None,
        reference_corpus_svc: ReferenceCorpusService | None = None,
    ):
        self.terminology_svc = terminology_svc
        self.rag_svc = rag_svc
        self.style_guide_svc = style_guide_svc
        self.llm_svc = llm_svc
        self.tm_exact_match_resolver = TMExactMatchResolver(rag_svc)
        # 可选注入：未传或 disabled 时所有 Web 搜索逻辑短路跳过
        self.web_search_svc = web_search_svc
        self.default_web_search_dense_threshold = web_search_dense_threshold
        self.vision_svc = vision_svc
        self.project_resources = project_resources
        self.reference_corpus_svc = reference_corpus_svc

    # ---------- 单句路径 ----------

    async def translate_single(
        self,
        text: str,
        *,
        protected_tokens: list[str] | None = None,
        enable_rag: bool = True,
        rag_threshold: float | None = None,
        rag_top_k: int | None = None,
        content_type: ContentType | None = None,
        rag_collection: str | None = None,
        enable_web_search: bool = False,
        web_search_dense_threshold: float | None = None,
        enable_vision: bool = True,
        project_id: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        use_tm_exact_match: bool = False,
        speaker: str | None = None,
        addressee: str | None = None,
        dialog_id: str | None = None,
        scene_id: str | None = None,
        relationship_stage: str | None = None,
        scene_tone: str | None = None,
        context_note: str | None = None,
    ) -> TranslationResult:
        """端到端翻译一句。失败时返回 status=error，不抛异常（保证批量不被单句拖垮）。

        ``content_type`` 传入非空时直接复用，跳过 LLM 预分类。

        ``enable_web_search=True`` 且术语 0 命中 + RAG 弱召回时，调用 Web 搜索补充背景。
        """
        source = (text or "").strip()
        if not source:
            return TranslationResult(
                source=text or "",
                translation="",
                status="error",
                error_msg="empty input",
            )

        project_ctx = self._resolve_project(
            project_id,
            rag_collection,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        enable_web_search = enable_web_search and project_ctx.allow_web_search
        # 显式 rag_collection 参数的优先级在 _resolve_project 里已经消化掉了（它高于
        # 项目勾选的库），这里统一只看解析结果，避免两处各判一次优先级。
        rag_collections = project_ctx.rag_collections

        if use_tm_exact_match:
            direct = (
                await self._resolve_tm_exact_matches(
                    [source],
                    collections=rag_collections,
                    content_type=content_type,
                    source_lang=project_ctx.source_lang,
                    target_lang=project_ctx.target_lang,
                )
            )[0]
            if direct is not None:
                return direct

        # Step 0: 文本类型分类（传入时跳过，否则 LLM 预分类）
        if content_type is None:
            content_type = await self._classify_text(source, style_guide_svc=project_ctx.style_guide_svc)
            logger.debug(
                "文本分类完成 chars=%d type=%s",
                len(source),
                content_type.value,
            )
        else:
            logger.debug(
                "复用文本分类 chars=%d type=%s",
                len(source),
                content_type.value,
            )

        # Step 1: 术语命中匹配（仅作为 Prompt 参考段，不修改原文）
        term_matches = project_ctx.terminology_svc.find_matches(source)

        # Step 2: RAG 检索（异常降级为空参考）
        reference_warning = None
        references: list[RAGSearchResult] = []
        diag: RAGDiagnostics = RAGDiagnostics(dense_top1=None, sparse_hits=0)
        if enable_rag:
            try:
                if self._web_search_active(enable_web_search):
                    references, diag = await self._search_with_diagnostics_multi(
                        source,
                        collections=rag_collections,
                        threshold=rag_threshold,
                        top_k=rag_top_k,
                        source_lang=project_ctx.source_lang,
                        target_lang=project_ctx.target_lang,
                    )
                else:
                    references = await self.rag_svc.search_collections(
                        source,
                        rag_collections,
                        threshold=rag_threshold,
                        top_k=rag_top_k,
                        source_lang=project_ctx.source_lang,
                        target_lang=project_ctx.target_lang,
                    )
            except Exception as exc:
                reference_warning = "参考资料读取失败，本次未使用资料参考"
                logger.warning("RAG 检索失败，跳过参考: %s", exc)
                references = []
                diag = RAGDiagnostics(dense_top1=None, sparse_hits=0)

        # Step 2.5: Web 搜索兜底（仅在术语 0 命中 + RAG 弱召回 + 用户启用时触发）
        web_refs, web_triggered = await self._maybe_web_search(
            source,
            term_matches=term_matches,
            diag=diag,
            enable_web_search=enable_web_search,
            user_threshold=web_search_dense_threshold,
            enable_vision=enable_vision,
            web_search_prefix=project_ctx.web_search_prefix,
            vision_system_prompt=project_ctx.vision_system_prompt,
        )

        # Step 3: Prompt 组装
        profile_context = (
            project_ctx.context_svc.render(
                [source],
                content_type=content_type.value,
                speakers=[speaker],
                addressees=[addressee],
                dialog_id=dialog_id,
                scene_ids=[scene_id],
                relationship_stages=[relationship_stage],
                scene_tones=[scene_tone],
                context_notes=[context_note],
            )
            if project_ctx.context_svc is not None
            else ""
        )
        reference_context = await self._reference_context(
            project_ctx,
            [source],
            term_matches,
            identity_values=[speaker, addressee],
            scene_keys=[dialog_id, scene_id],
        )
        project_context = self._join_context(profile_context, reference_context)
        messages = build_single_messages(
            source,
            term_matches,
            references,
            content_type,
            web_refs=web_refs,
            style_guide_svc=project_ctx.style_guide_svc,
            base_system=project_ctx.base_system,
            target_lang=project_ctx.target_lang,
            project_context=project_context,
            protected_tokens=protected_tokens,
        )

        image_analysis = extract_image_analysis(web_refs)

        # Step 4: LLM 翻译
        try:
            raw = await self.llm_svc.translate(messages)
            translation, translation_reason = parse_single_llm_output(raw)
        except TranslationError as exc:
            return TranslationResult(
                source=source,
                translation=f"[ERROR: AI_FAIL] {source}",
                status="error",
                content_type=content_type.value,
                terminology_used=self._term_used_view(term_matches),
                rag_references=self._refs_view(references),
                web_references=self._web_view(web_refs),
                web_search_triggered=web_triggered if enable_web_search else None,
                image_analysis=image_analysis,
                error_msg=str(exc),
            )

        # Step 5: 输出
        return TranslationResult(
            source=source,
            translation=translation,
            translation_reason="；".join(filter(None, [translation_reason, reference_warning])) or None,
            status="success",
            content_type=content_type.value,
            terminology_used=self._term_used_view(term_matches),
            rag_references=self._refs_view(references),
            web_references=self._web_view(web_refs),
            web_search_triggered=web_triggered if enable_web_search else None,
            image_analysis=image_analysis,
        )

    # ---------- 整组路径 ----------

    async def translate_group(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]] | None = None,
        enable_rag: bool = True,
        rag_threshold: float | None = None,
        rag_top_k: int | None = None,
        content_type: ContentType | None = None,
        rag_collection: str | None = None,
        enable_web_search: bool = False,
        web_search_dense_threshold: float | None = None,
        enable_vision: bool = True,
        project_id: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        use_tm_exact_match: bool = False,
    ) -> list[TranslationResult]:
        """整组并排翻译。所有句子共享结构模板，要求 LLM 用同一目标语句式。

        输入 N 句、输出 N 句，顺序与输入对齐。失败（LLM 报错 / 解析失败）时
        自动 fallback 为逐句 ``translate_single``，确保对外语义与单句路径一致。

        ``content_type`` 传入非空时直接复用，跳过 LLM 预分类。

        ``enable_web_search=True`` 时只对**代表句**（template_repr 或首句）发一次 Web
        搜索，结果整组共享。
        """
        if not sources:
            return []
        token_lists = protected_tokens or [[] for _ in sources]
        if len(token_lists) != len(sources):
            raise ValueError("protected_tokens 长度必须与 sources 一致")
        if len(sources) == 1:
            return [
                await self.translate_single(
                    sources[0],
                    protected_tokens=token_lists[0],
                    enable_rag=enable_rag,
                    rag_threshold=rag_threshold,
                    rag_top_k=rag_top_k,
                    content_type=content_type,
                    rag_collection=rag_collection,
                    enable_web_search=enable_web_search,
                    web_search_dense_threshold=web_search_dense_threshold,
                    enable_vision=enable_vision,
                    project_id=project_id,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    use_tm_exact_match=use_tm_exact_match,
                )
            ]

        cleaned = [(s or "").strip() for s in sources]
        project_ctx = self._resolve_project(
            project_id,
            rag_collection,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        enable_web_search = enable_web_search and project_ctx.allow_web_search
        # 见 translate_single：显式 rag_collection 已在 _resolve_project 里定胜负。
        rag_collections = project_ctx.rag_collections
        if not all(cleaned):
            # 出现空串时回退单句（translate_single 会对空串返回 error 结果）
            return await self._fallback_singles(
                sources,
                protected_tokens=token_lists,
                enable_rag=enable_rag,
                rag_threshold=rag_threshold,
                rag_top_k=rag_top_k,
                content_type=content_type,
                rag_collection=rag_collection,
                enable_web_search=enable_web_search,
                web_search_dense_threshold=web_search_dense_threshold,
                enable_vision=enable_vision,
                project_id=project_id,
                source_lang=source_lang,
                target_lang=target_lang,
                use_tm_exact_match=use_tm_exact_match,
            )

        direct_results: list[TranslationResult | None] = [None] * len(cleaned)
        if use_tm_exact_match:
            direct_results = await self._resolve_tm_exact_matches(
                cleaned,
                collections=rag_collections,
                content_type=content_type,
                source_lang=project_ctx.source_lang,
                target_lang=project_ctx.target_lang,
            )
            if all(r is not None for r in direct_results):
                return [r for r in direct_results if r is not None]

        # Step 0: 分类（传入时跳过，否则对代表句预分类）
        if content_type is None:
            content_type = await self._classify_text(
                cleaned[0], style_guide_svc=project_ctx.style_guide_svc
            )
            logger.debug(
                "整组分类完成 size=%d representative_chars=%d type=%s",
                len(cleaned),
                len(cleaned[0]),
                content_type.value,
            )
        else:
            logger.debug(
                "复用整组分类 size=%d representative_chars=%d type=%s",
                len(cleaned),
                len(cleaned[0]),
                content_type.value,
            )
        for direct in direct_results:
            if direct is not None and direct.content_type is None:
                direct.content_type = content_type.value

        # Step 1: 术语命中（对每句独立扫描后并集去重，保持出现顺序）
        term_matches = self._collect_terms(
            cleaned, terminology_svc=project_ctx.terminology_svc
        )

        # Step 2: RAG（每句并行检索，按 score 合并去重）
        reference_warning = None
        references: list[RAGSearchResult] = []
        if enable_rag:
            references, reference_warning = await self._collect_references(
                cleaned,
                threshold=rag_threshold,
                top_k=rag_top_k,
                collections=rag_collections,
                source_lang=project_ctx.source_lang,
                target_lang=project_ctx.target_lang,
            )

        # Step 2.5: 整组 Web 搜索兜底（只用代表句触发，整组共享一次结果）
        template_hint = common_template_repr(cleaned)
        web_refs, web_triggered = await self._group_web_search_multi(
            cleaned,
            template_hint=template_hint,
            term_matches=term_matches,
            enable_rag=enable_rag,
            rag_threshold=rag_threshold,
            rag_collections=rag_collections,
            enable_web_search=enable_web_search,
            user_threshold=web_search_dense_threshold,
            enable_vision=enable_vision,
            web_search_prefix=project_ctx.web_search_prefix,
            vision_system_prompt=project_ctx.vision_system_prompt,
            source_lang=project_ctx.source_lang,
            target_lang=project_ctx.target_lang,
        )

        # Step 3: 构建整组 prompt
        profile_context = (
            project_ctx.context_svc.render(cleaned, content_type=content_type.value)
            if project_ctx.context_svc is not None
            else ""
        )
        reference_context = await self._reference_context(
            project_ctx,
            cleaned,
            term_matches,
        )
        project_context = self._join_context(profile_context, reference_context)
        messages = build_group_messages(
            cleaned,
            term_matches,
            references,
            content_type,
            template_hint,
            web_refs=web_refs,
            style_guide_svc=project_ctx.style_guide_svc,
            base_system=project_ctx.base_system,
            target_lang=project_ctx.target_lang,
            locked_tm_results=direct_results,
            project_context=project_context,
            protected_tokens=token_lists,
        )

        # Step 4: LLM 调用
        try:
            raw = await self.llm_svc.translate(messages)
        except TranslationError as exc:
            logger.warning("整组翻译 LLM 失败，回退单句: %s", exc)
            fallback_results = await self._fallback_singles(
                sources,
                protected_tokens=token_lists,
                enable_rag=enable_rag,
                rag_threshold=rag_threshold,
                rag_top_k=rag_top_k,
                rag_collection=rag_collection,
                enable_web_search=enable_web_search,
                web_search_dense_threshold=web_search_dense_threshold,
                enable_vision=enable_vision,
                project_id=project_id,
                source_lang=source_lang,
                target_lang=target_lang,
                content_type=content_type,
                use_tm_exact_match=use_tm_exact_match,
            )
            return merge_exact_results(direct_results, fallback_results)

        # Step 5: 解析编号输出
        parsed = parse_numbered_output(raw, expected=len(cleaned))
        if parsed is None:
            logger.warning(
                "整组翻译输出解析失败 expected=%d output_chars=%d，回退单句",
                len(cleaned),
                len(raw),
            )
            fallback_results = await self._fallback_singles(
                sources,
                protected_tokens=token_lists,
                enable_rag=enable_rag,
                rag_threshold=rag_threshold,
                rag_top_k=rag_top_k,
                rag_collection=rag_collection,
                enable_web_search=enable_web_search,
                web_search_dense_threshold=web_search_dense_threshold,
                enable_vision=enable_vision,
                project_id=project_id,
                source_lang=source_lang,
                target_lang=target_lang,
                content_type=content_type,
                use_tm_exact_match=use_tm_exact_match,
            )
            return merge_exact_results(direct_results, fallback_results)

        term_view = self._term_used_view(term_matches)
        refs_view = self._refs_view(references)
        web_view = self._web_view(web_refs)
        web_triggered_view = web_triggered if enable_web_search else None
        image_analysis = extract_image_analysis(web_refs)
        generated_results = [
            TranslationResult(
                source=src,
                translation=tr,
                translation_reason="；".join(filter(None, [reason, reference_warning])) or None,
                status="success",
                content_type=content_type.value,
                terminology_used=term_view,
                rag_references=refs_view,
                web_references=web_view,
                web_search_triggered=web_triggered_view,
                image_analysis=image_analysis,
            )
            for src, (tr, reason) in zip(cleaned, parsed)
        ]
        return merge_exact_results(direct_results, generated_results)

    # ---------- 对话路径 ----------

    async def translate_dialog(
        self,
        sources: list[str],
        speakers: list[str | None],
        *,
        protected_tokens: list[list[str]] | None = None,
        dialog_id: str | None = None,
        times: list[float | None] | None = None,
        enable_rag: bool = True,
        rag_threshold: float | None = None,
        rag_top_k: int | None = None,
        content_type: ContentType | None = None,
        rag_collection: str | None = None,
        enable_web_search: bool = False,
        web_search_dense_threshold: float | None = None,
        enable_vision: bool = True,
        project_id: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        use_tm_exact_match: bool = False,
        addressees: list[str | None] | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
    ) -> list[TranslationResult]:
        """整段对话翻译。``sources`` 已按对话发生顺序排列，``speakers`` 与之等长。

        失败策略与 ``translate_group`` 不同：LLM 报错或输出对齐解析失败时，整段
        对话所有句子统一返回 ``status=error``，等待人工检查，**不回退单句**——因为
        丢失上下文的单句译文质量反而更差。

        ``len(sources) == 1`` 时直接走 ``translate_single`` 路径。
        """
        if not sources:
            return []
        token_lists = protected_tokens or [[] for _ in sources]
        if len(token_lists) != len(sources):
            raise ValueError("protected_tokens 长度必须与 sources 一致")
        if len(speakers) != len(sources):
            raise ValueError(
                f"speakers 长度({len(speakers)}) 与 sources 长度({len(sources)}) 不一致"
            )
        if times is not None and len(times) != len(sources):
            raise ValueError(
                f"times 长度({len(times)}) 与 sources 长度({len(sources)}) 不一致"
            )
        optional_context = {
            "addressees": addressees,
            "scene_ids": scene_ids,
            "relationship_stages": relationship_stages,
            "scene_tones": scene_tones,
            "context_notes": context_notes,
        }
        for field_name, values in optional_context.items():
            if values is not None and len(values) != len(sources):
                raise ValueError(
                    f"{field_name} 长度({len(values)}) 与 sources 长度({len(sources)}) 不一致"
                )

        if len(sources) == 1:
            return [
                await self.translate_single(
                    sources[0],
                    protected_tokens=token_lists[0],
                    enable_rag=enable_rag,
                    rag_threshold=rag_threshold,
                    rag_top_k=rag_top_k,
                    content_type=content_type,
                    rag_collection=rag_collection,
                    enable_web_search=enable_web_search,
                    web_search_dense_threshold=web_search_dense_threshold,
                    enable_vision=enable_vision,
                    project_id=project_id,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    use_tm_exact_match=use_tm_exact_match,
                    speaker=speakers[0],
                    addressee=addressees[0] if addressees else None,
                    dialog_id=dialog_id,
                    scene_id=scene_ids[0] if scene_ids else None,
                    relationship_stage=(
                        relationship_stages[0] if relationship_stages else None
                    ),
                    scene_tone=scene_tones[0] if scene_tones else None,
                    context_note=context_notes[0] if context_notes else None,
                )
            ]

        cleaned = [(s or "").strip() for s in sources]
        project_ctx = self._resolve_project(
            project_id,
            rag_collection,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        enable_web_search = enable_web_search and project_ctx.allow_web_search
        # 见 translate_single：显式 rag_collection 已在 _resolve_project 里定胜负。
        rag_collections = project_ctx.rag_collections
        if not all(cleaned):
            # 出现空句时退化为单句路径，translate_single 会对空串返回 error
            return await self._fallback_singles(
                sources,
                protected_tokens=token_lists,
                enable_rag=enable_rag,
                rag_threshold=rag_threshold,
                rag_top_k=rag_top_k,
                content_type=content_type,
                rag_collection=rag_collection,
                enable_web_search=enable_web_search,
                web_search_dense_threshold=web_search_dense_threshold,
                enable_vision=enable_vision,
                project_id=project_id,
                source_lang=source_lang,
                target_lang=target_lang,
                use_tm_exact_match=use_tm_exact_match,
                speakers=speakers,
                addressees=addressees,
                dialog_id=dialog_id,
                scene_ids=scene_ids,
                relationship_stages=relationship_stages,
                scene_tones=scene_tones,
                context_notes=context_notes,
            )

        direct_results: list[TranslationResult | None] = [None] * len(cleaned)
        if use_tm_exact_match:
            direct_results = await self._resolve_tm_exact_matches(
                cleaned,
                collections=rag_collections,
                content_type=content_type,
                source_lang=project_ctx.source_lang,
                target_lang=project_ctx.target_lang,
            )
            if all(r is not None for r in direct_results):
                return [r for r in direct_results if r is not None]

        # Step 0: 分类（传入时跳过；否则对代表句预分类）
        if content_type is None:
            content_type = await self._classify_text(
                cleaned[0], style_guide_svc=project_ctx.style_guide_svc
            )
        for direct in direct_results:
            if direct is not None and direct.content_type is None:
                direct.content_type = content_type.value

        # Step 1: 术语命中并集
        term_matches = self._collect_terms(
            cleaned, terminology_svc=project_ctx.terminology_svc
        )

        # Step 2: RAG
        reference_warning = None
        references: list[RAGSearchResult] = []
        if enable_rag:
            references, reference_warning = await self._collect_references(
                cleaned,
                threshold=rag_threshold,
                top_k=rag_top_k,
                collections=rag_collections,
                source_lang=project_ctx.source_lang,
                target_lang=project_ctx.target_lang,
            )

        # Step 2.5: 对话 Web 搜索兜底（用首句作代表句，整段共享）
        web_refs, web_triggered = await self._group_web_search_multi(
            cleaned,
            template_hint="",
            term_matches=term_matches,
            enable_rag=enable_rag,
            rag_threshold=rag_threshold,
            rag_collections=rag_collections,
            enable_web_search=enable_web_search,
            user_threshold=web_search_dense_threshold,
            enable_vision=enable_vision,
            web_search_prefix=project_ctx.web_search_prefix,
            vision_system_prompt=project_ctx.vision_system_prompt,
            source_lang=project_ctx.source_lang,
            target_lang=project_ctx.target_lang,
        )

        # Step 3: 对话 prompt（times 仅用于排序，不进 prompt）
        profile_context = (
            project_ctx.context_svc.render(
                cleaned,
                content_type=content_type.value,
                speakers=speakers,
                addressees=addressees,
                dialog_id=dialog_id,
                scene_ids=scene_ids,
                relationship_stages=relationship_stages,
                scene_tones=scene_tones,
                context_notes=context_notes,
            )
            if project_ctx.context_svc is not None
            else ""
        )
        reference_context = await self._reference_context(
            project_ctx,
            cleaned,
            term_matches,
            identity_values=[*(speakers or []), *(addressees or [])],
            scene_keys=[dialog_id, *(scene_ids or [])],
        )
        project_context = self._join_context(profile_context, reference_context)
        messages = build_dialog_messages(
            cleaned,
            speakers,
            term_matches,
            references,
            content_type,
            dialog_id,
            web_refs=web_refs,
            style_guide_svc=project_ctx.style_guide_svc,
            base_system=project_ctx.base_system,
            target_lang=project_ctx.target_lang,
            locked_tm_results=direct_results,
            project_context=project_context,
            protected_tokens=token_lists,
        )

        term_view = self._term_used_view(term_matches)
        refs_view = self._refs_view(references)
        web_view = self._web_view(web_refs)
        web_triggered_view = web_triggered if enable_web_search else None
        image_analysis = extract_image_analysis(web_refs)

        # Step 4: LLM
        try:
            raw = await self.llm_svc.translate(messages)
        except TranslationError as exc:
            logger.warning(
                "对话翻译 LLM 失败 dialog_id=%s n=%d: %s", dialog_id, len(cleaned), exc
            )
            error_results = self._dialog_error_results(
                cleaned,
                content_type,
                term_view,
                refs_view,
                reason="DIALOG_LLM_FAIL",
                error_msg=str(exc),
                web_view=web_view,
                web_triggered=web_triggered_view,
                image_analysis=image_analysis,
            )
            return merge_exact_results(direct_results, error_results)

        # Step 5: 解析编号输出
        # 对话路径不强求编号为 {1..N}：LLM 可能保留 time 风格的数字（如游戏内部的
        # 时间码）。只要求 N 行编号、按顺序映射到 N 个原文位置即可。
        parsed = parse_numbered_output_positional(raw, expected=len(cleaned))
        if parsed is None:
            logger.warning(
                "对话翻译输出解析失败 dialog_id=%s expected=%d output_chars=%d",
                dialog_id,
                len(cleaned),
                len(raw),
            )
            error_results = self._dialog_error_results(
                cleaned,
                content_type,
                term_view,
                refs_view,
                reason="DIALOG_PARSE_FAIL",
                error_msg=f"对话整段输出解析失败（期望 {len(cleaned)} 行）",
                web_view=web_view,
                web_triggered=web_triggered_view,
                image_analysis=image_analysis,
            )
            return merge_exact_results(direct_results, error_results)

        generated_results = [
            TranslationResult(
                source=src,
                translation=tr,
                translation_reason="；".join(filter(None, [reason, reference_warning])) or None,
                status="success",
                content_type=content_type.value,
                terminology_used=term_view,
                rag_references=refs_view,
                web_references=web_view,
                web_search_triggered=web_triggered_view,
                image_analysis=image_analysis,
            )
            for src, (tr, reason) in zip(cleaned, parsed)
        ]
        return merge_exact_results(direct_results, generated_results)

    @staticmethod
    def _dialog_error_results(
        cleaned: list[str],
        content_type: ContentType,
        term_view: list[dict],
        refs_view: list[dict] | None,
        *,
        reason: str,
        error_msg: str,
        web_view: list[dict] | None = None,
        web_triggered: bool | None = None,
        image_analysis: str | None = None,
    ) -> list[TranslationResult]:
        return [
            TranslationResult(
                source=src,
                translation=f"[ERROR: {reason}] {src}",
                status="error",
                content_type=content_type.value,
                terminology_used=term_view,
                rag_references=refs_view,
                web_references=web_view,
                web_search_triggered=web_triggered,
                image_analysis=image_analysis,
                error_msg=error_msg,
            )
            for src in cleaned
        ]

    # ---------- helpers ----------

    def _resolve_project(
        self,
        project_id: str | None,
        rag_collection: str | None,
        *,
        source_lang: str | None,
        target_lang: str | None,
    ) -> _ProjectContext:
        if project_id and self.project_resources is not None:
            profile = self.project_resources.profile(project_id)
            resolved_source, resolved_target = resolve_project_language_pair(
                project_source_lang=profile.source_lang,
                project_target_lang=profile.target_lang,
                project_target_langs=profile.target_langs,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            active_profile = replace(
                profile,
                source_lang=resolved_source,
                target_lang=resolved_target,
                language_pair=f"{resolved_source.upper()}-{resolved_target.upper()}",
            )
            prompt_notes = self.project_resources.prompt_notes(project_id)
            return _ProjectContext(
                terminology_svc=self.project_resources.terminology(
                    project_id,
                    target_lang=resolved_target,
                ),
                style_guide_svc=self.project_resources.style_guide(project_id, target_lang=resolved_target),
                # 项目勾选的库优先：rag_library_ids=None（从没设置过）才回落到项目
                # 自己的 qdrant_collection（历史项目行为），[]（显式一个都不勾）就是
                # 不查、不回落——这两者语义不同，交给 resolve_collections 区分。
                # 调用方显式传 rag_collection 时以它为准：那是「临时指定单个库」的
                # 逃生舱，过去优先级最高，不能因为多库改造被降级。
                rag_collections=(
                    (rag_collection,)
                    if rag_collection
                    else tuple(
                        resolve_collections(
                            profile.rag_library_ids, profile.qdrant_collection
                        )
                    )
                ),
                base_system=base_system_for_project(active_profile, prompt_notes),
                source_lang=resolved_source,
                target_lang=resolved_target,
                web_search_prefix=profile.web_search_prefix,
                allow_web_search=profile.allow_web_search,
                vision_system_prompt=profile.vision_system_prompt,
                context_svc=self.project_resources.project_context(project_id),
                reference_collection=getattr(
                    profile, "reference_qdrant_collection", None
                ),
                reference_config=getattr(profile, "reference_context", {}) or {},
            )
        if project_id and self.project_resources is None:
            logger.warning("收到 project_id=%s，但未配置 ProjectResourceManager，使用旧全局状态", project_id)
        resolved_source, resolved_target = resolve_optional_language_pair(
            source_lang,
            target_lang,
        )
        resolved_source = resolved_source or "zh"
        resolved_target = resolved_target or "en"
        return _ProjectContext(
            terminology_svc=self.terminology_svc,
            style_guide_svc=self.style_guide_svc,
            # 没有项目档案（旧全局状态）时沿用改造前的语义：显式 rag_collection 优先，
            # 否则用 RAGService 的默认 collection。过去是传 collection=None 让
            # RAGService 自己回落默认库，多库改造后没有这个隐式回落了，所以在构造
            # context 时就把默认库显式写进来，保持等价。
            rag_collections=tuple(
                item for item in (rag_collection or self.rag_svc.collection,) if item
            ),
            base_system=(
                f"{BASE_SYSTEM.rstrip()}\n\n## 项目背景\n"
                f"语言方向：{resolved_source.upper()}-{resolved_target.upper()}\n"
                f"请将源语言文本翻译为 {resolved_target}。"
            ),
            source_lang=resolved_source,
            target_lang=resolved_target,
            web_search_prefix=None,
            allow_web_search=True,
            vision_system_prompt=None,
            context_svc=None,
            reference_collection=None,
            reference_config={},
        )

    async def _reference_context(
        self,
        project_ctx: _ProjectContext,
        sources: list[str],
        term_matches: list[TermEntry],
        *,
        identity_values: list[str | None] | None = None,
        scene_keys: list[str | None] | None = None,
    ) -> str:
        if self.reference_corpus_svc is None or not project_ctx.reference_collection:
            return ""
        contextual_terms = list(term_matches)
        for value in identity_values or []:
            if str(value or "").strip():
                contextual_terms.extend(
                    project_ctx.terminology_svc.find_matches(str(value))
                )
        deduped: list[TermEntry] = []
        seen: set[tuple[str, str]] = set()
        for term in contextual_terms:
            key = (term.source.strip(), term.target.strip())
            if not all(key) or key in seen:
                continue
            seen.add(key)
            deduped.append(term)
        if not deduped:
            return ""

        query_parts = [
            *[str(source or "").strip() for source in sources],
            *[str(value or "").strip() for value in identity_values or []],
            *[term.source for term in deduped],
            *[term.target for term in deduped],
        ]
        query = "\n".join(part for part in query_parts if part)
        scene_chapter_map = project_ctx.reference_config.get("scene_chapter_map")
        chapter_numbers: set[int] = set()
        if isinstance(scene_chapter_map, dict):
            for scene_key in scene_keys or []:
                mapped = scene_chapter_map.get(str(scene_key or "").strip())
                if isinstance(mapped, list):
                    chapter_numbers.update(
                        number
                        for number in mapped
                        if isinstance(number, int) and number > 0
                    )
        top_k = _bounded_positive_int(
            project_ctx.reference_config.get("top_k"), default=3, maximum=6
        )
        try:
            hits = await self.reference_corpus_svc.search(
                query,
                collection=project_ctx.reference_collection,
                required_source_aliases=[term.source for term in deduped],
                chapter_numbers=chapter_numbers,
                top_k=top_k,
            )
        except Exception as exc:
            logger.warning("项目英文参考语料检索失败，跳过: %s", exc)
            return ""
        return self.reference_corpus_svc.render(
            hits,
            target_anchors=[term.target for term in deduped],
            max_chars=_bounded_positive_int(
                project_ctx.reference_config.get("max_chars"),
                default=3600,
                maximum=6000,
            ),
            excerpt_chars=_bounded_positive_int(
                project_ctx.reference_config.get("excerpt_chars"),
                default=900,
                maximum=1400,
            ),
        )

    @staticmethod
    def _join_context(*parts: str) -> str:
        return "\n\n".join(part.strip() for part in parts if part and part.strip())

    async def _search_with_diagnostics_multi(
        self,
        query: str,
        *,
        collections: tuple[str, ...],
        threshold: float | None,
        top_k: int | None,
        source_lang: str | None,
        target_lang: str | None,
    ) -> tuple[list[RAGSearchResult], RAGDiagnostics]:
        """多库检索 + 合并诊断信息（供 web search 的「弱召回」判断使用）。

        ``RAGService`` 只有单库版的 ``search_with_diagnostics``，所以多库时在这里
        扇出并发调用，而不是给 RAGService 加新方法。合并规则：

        - 参考段：各库结果按 score 降序合并后取 Top-K，与 ``search_collections``
          的取法一致——开不开 web search 不该让参考段的来源和排序变样；
        - ``dense_top1`` 取各库最大值：只要有一个库能高相似度召回，就不算弱召回；
        - ``sparse_hits`` 取各库之和：任一库有 lexical 命中都算有召回。

        两个诊断值都朝「算作有召回」的方向合并，因为 web search 的触发条件是
        「术语 0 命中 + RAG 弱召回」：项目订阅了多个库时真正该问的是"勾选的库**都**
        召回不到吗"，而不是"某一个库召回不到吗"——后者会在别的库明明有强命中时
        白白触发一次外部搜索。单库时直接透传，与改造前逐字节一致。
        """
        if not collections:
            # 一个库都没勾（rag_library_ids=[]）：没有 RAG 可诊断。诊断值留空会让
            # 下面的弱召回判断成立，从而允许 web search 兜底——本地一条语料都没有时
            # 这恰恰是想要的结果。
            return [], RAGDiagnostics(dense_top1=None, sparse_hits=0)
        if len(collections) == 1:
            return await self.rag_svc.search_with_diagnostics(
                query,
                threshold=threshold,
                top_k=top_k,
                collection=collections[0],
                source_lang=source_lang,
                target_lang=target_lang,
            )

        outcomes = await asyncio.gather(
            *(
                self.rag_svc.search_with_diagnostics(
                    query,
                    threshold=threshold,
                    top_k=top_k,
                    collection=collection,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
                for collection in collections
            ),
            return_exceptions=True,
        )

        failures = [item for item in outcomes if isinstance(item, BaseException)]
        if len(failures) == len(outcomes):
            # 全部库都失败：把异常交回调用方，沿用既有的「RAG 失败降级为空参考」分支；
            # 部分失败则只记日志跳过，不让一个坏库把整次检索拖没。
            raise failures[0]

        merged: list[RAGSearchResult] = []
        dense_top1: float | None = None
        sparse_hits = 0
        for collection, outcome in zip(collections, outcomes):
            if isinstance(outcome, BaseException):
                logger.warning("多库诊断检索跳过 %s: %s", collection, outcome)
                continue
            refs, diag = outcome
            merged.extend(refs)
            sparse_hits += diag.sparse_hits
            if diag.dense_top1 is not None:
                dense_top1 = (
                    diag.dense_top1
                    if dense_top1 is None
                    else max(dense_top1, diag.dense_top1)
                )

        merged.sort(key=lambda item: item.score, reverse=True)
        k = self.rag_svc.top_k if top_k is None else top_k
        return merged[:k], RAGDiagnostics(dense_top1=dense_top1, sparse_hits=sparse_hits)

    async def _resolve_tm_exact_matches(
        self,
        sources: list[str],
        *,
        collections: tuple[str, ...],
        content_type: ContentType | None,
        source_lang: str | None,
        target_lang: str | None,
    ) -> list[TranslationResult | None]:
        """多库下的 TM 精确匹配：逐库查，按勾选顺序取第一个命中的库。

        ``TMExactMatchResolver`` / ``find_exact_source_matches_many`` 都只接受单个
        collection，所以在这里按库扇出，而不是把多库压成第一个库：压掉的话用户勾了
        3 个库却只有第 1 个库参与精确匹配，而且界面不会有任何提示。

        精确匹配的 score 恒为 1.0（就是 source 完全相等），跨库没有可比性，因此平局
        按「用户勾选顺序靠前优先」，与 ``resolve_collections`` 保持勾选顺序的约定一致。
        """
        if not collections:
            # 一个库都没勾：不能把 None 透传下去——RAGService 会把 None 当成「用默认
            # collection」，等于绕开用户的勾选。显式返回「没有命中」。
            return [None] * len(sources)
        if len(collections) == 1:
            return await self.tm_exact_match_resolver.resolve_many(
                sources,
                collection=collections[0],
                content_type=content_type,
                source_lang=source_lang,
                target_lang=target_lang,
            )

        outcomes = await asyncio.gather(
            *(
                self.tm_exact_match_resolver.resolve_many(
                    sources,
                    collection=collection,
                    content_type=content_type,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
                for collection in collections
            ),
            return_exceptions=True,
        )

        merged: list[TranslationResult | None] = []
        for index in range(len(sources)):
            hit: TranslationResult | None = None
            for outcome in outcomes:
                if isinstance(outcome, BaseException) or outcome[index] is None:
                    continue
                hit = outcome[index]
                break
            merged.append(hit)
        return merged

    async def _group_web_search_multi(
        self,
        cleaned: list[str],
        *,
        template_hint: str,
        term_matches: list[TermEntry],
        enable_rag: bool,
        rag_threshold: float | None,
        rag_collections: tuple[str, ...],
        enable_web_search: bool,
        user_threshold: float | None,
        enable_vision: bool = True,
        web_search_prefix: str | None = None,
        vision_system_prompt: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> tuple[list[WebSearchResult], bool]:
        """整组 / 整段对话的 web search 兜底，诊断值取自**全部**勾选的库。

        基类的 ``_group_web_search`` 只收单个 ``rag_collection``；把多库压成一个库
        传进去，触发判断就只看得到第一个库——别的库有强召回时仍会误触发 web search，
        和单句路径的口径不一致。所以这里复用同一套合并诊断，只借用基类的
        ``_maybe_web_search`` 做实际的触发与搜索。
        """
        if not self._web_search_active(enable_web_search) or not enable_rag:
            return [], False

        representative_query = template_hint if template_hint else cleaned[0]
        try:
            _, diagnostics = await self._search_with_diagnostics_multi(
                representative_query,
                collections=rag_collections,
                threshold=rag_threshold,
                top_k=1,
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

    async def _classify_text(
        self,
        source: str,
        hint: str | None = None,
        *,
        style_guide_svc: StyleGuideService | None = None,
    ) -> ContentType:
        """对文本进行类型分类；失败时静默降级为 UNKNOWN。

        ``hint`` 传入时先尝试直接匹配为 ContentType，匹配成功则跳过 LLM 调用。
        """
        if hint:
            # 精确匹配
            for ct in ContentType:
                if ct.value == hint:
                    return ct
            # 宽松匹配（用户可能用了别名或大小写不一致）
            hint_norm = hint.strip()
            for ct in ContentType:
                if ct != ContentType.UNKNOWN and ct.value in hint_norm:
                    return ct

        sg = style_guide_svc or self.style_guide_svc
        if not sg.loaded:
            return ContentType.UNKNOWN
        messages = sg.build_classification_messages(source)
        raw = await self.llm_svc.classify(messages)
        if raw in {ct.value for ct in ContentType}:
            return ContentType(raw)
        # 宽松匹配：LLM 可能输出含有类型名的短语
        for ct in ContentType:
            if ct != ContentType.UNKNOWN and ct.value in raw:
                return ct
        logger.debug("分类结果不匹配已知类型，退化为 UNKNOWN chars=%d", len(raw))
        return ContentType.UNKNOWN

    def _collect_terms(
        self,
        sources: list[str],
        *,
        terminology_svc: TerminologyService | None = None,
    ) -> list[TermEntry]:
        """对一组句子取术语命中并集，按首次出现顺序去重。"""
        seen: set[str] = set()
        out: list[TermEntry] = []
        terms = terminology_svc or self.terminology_svc
        for s in sources:
            for entry in terms.find_matches(s):
                if entry.source in seen:
                    continue
                seen.add(entry.source)
                out.append(entry)
        return out

    async def _collect_references(
        self,
        sources: list[str],
        *,
        threshold: float | None,
        top_k: int | None,
        collections: tuple[str, ...] = (),
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> tuple[list[RAGSearchResult], str | None]:
        """对一组句子并行做 RAG 检索，按 (source,target) 去重并按 score 降序保留。

        每句都在**全部**勾选的库上检索（``search_collections`` 自己负责合并排序），
        单句检索异常不会拖垮整组，错误会被吞掉记日志。
        """
        try:
            results = await asyncio.gather(
                *(
                    self.rag_svc.search_collections(
                        s,
                        collections,
                        threshold=threshold,
                        top_k=top_k,
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                    for s in sources
                ),
                return_exceptions=True,
            )
        except Exception as exc:
            logger.warning("整组 RAG 检索整体失败: %s", exc)
            return [], "参考资料读取失败，本次未使用资料参考"

        seen: dict[tuple[str, str], RAGSearchResult] = {}
        for r in results:
            if isinstance(r, Exception):
                logger.debug("整组 RAG 单句失败已忽略: %s", r)
                continue
            for ref in r:
                key = (ref.source, ref.target)
                prev = seen.get(key)
                if prev is None or ref.score > prev.score:
                    seen[key] = ref

        merged = sorted(seen.values(), key=lambda r: r.score, reverse=True)
        per_query_k = top_k if top_k is not None else self.rag_svc.top_k
        cap = max(per_query_k, per_query_k * 2)
        warning = "部分参考资料读取失败" if any(isinstance(result, Exception) for result in results) else None
        return merged[:cap], warning

    async def _fallback_singles(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]] | None = None,
        enable_rag: bool,
        rag_threshold: float | None,
        rag_top_k: int | None,
        content_type: ContentType | None = None,
        rag_collection: str | None = None,
        enable_web_search: bool = False,
        web_search_dense_threshold: float | None = None,
        enable_vision: bool = True,
        project_id: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        use_tm_exact_match: bool = False,
        speakers: list[str | None] | None = None,
        addressees: list[str | None] | None = None,
        dialog_id: str | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
    ) -> list[TranslationResult]:
        out: list[TranslationResult] = []
        token_lists = protected_tokens or [[] for _ in sources]
        for index, (src, tokens) in enumerate(zip(sources, token_lists, strict=True)):
            out.append(
                await self.translate_single(
                    src,
                    protected_tokens=tokens,
                    enable_rag=enable_rag,
                    rag_threshold=rag_threshold,
                    rag_top_k=rag_top_k,
                    content_type=content_type,
                    rag_collection=rag_collection,
                    enable_web_search=enable_web_search,
                    web_search_dense_threshold=web_search_dense_threshold,
                    enable_vision=enable_vision,
                    project_id=project_id,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    use_tm_exact_match=use_tm_exact_match,
                    speaker=speakers[index] if speakers else None,
                    addressee=addressees[index] if addressees else None,
                    dialog_id=dialog_id,
                    scene_id=scene_ids[index] if scene_ids else None,
                    relationship_stage=(
                        relationship_stages[index] if relationship_stages else None
                    ),
                    scene_tone=scene_tones[index] if scene_tones else None,
                    context_note=context_notes[index] if context_notes else None,
                )
            )
        return out


def _bounded_positive_int(value, *, default: int, maximum: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return min(parsed, maximum) if parsed > 0 else default


__all__ = ["TranslationPipeline"]
