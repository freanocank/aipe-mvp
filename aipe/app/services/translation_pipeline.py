"""翻译 Pipeline 编排：术语命中 → RAG → Prompt → LLM → 输出。

术语命中结果与 RAG 检索结果一同作为 Prompt 的参考段，由 LLM 结合语境决定是否采用，
避免占位符强替换带来的"硬翻译"。

提供三条调用路径：
- ``translate_single``：单句无状态端到端翻译（默认路径）
- ``translate_group``：整组并排翻译（结构高度相似的句子用同一目标语句式，保证一致性）
- ``translate_dialog``：保留人物与场景信息，整段翻译
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from copy import copy
from dataclasses import dataclass, replace
from typing import TypedDict, Unpack

from app.errors import TranslationError
from app.observability import safe_exception_stack
from app.schemas.rag import RAGSearchResult
from app.schemas.terminology import TermEntry
from app.schemas.translate import TranslationResult
from app.schemas.web_search import WebSearchResult
from app.services.languages import (
    resolve_optional_language_pair,
    resolve_project_language_pair,
)
from app.services.llm_service import LLMService
from app.services.project_context_service import (
    ProjectContextService,
    format_row_context,
)
from app.services.project_service import ProjectResourceManager
from app.services.rag_library_service import (
    resolve_collections,
    resolve_project_collections,
)
from app.services.rag_service import (
    RAGDiagnostics,
    RAGService,
    rank_references,
    search_libraries,
)
from app.services.reference_corpus_service import ReferenceCorpusService
from app.services.style_guide_service import (
    ContentType,
    StyleGuideService,
    resolve_content_type,
)
from app.services.terminology_service import TerminologyService
from app.services.translation_memory import TMExactMatchResolver, merge_exact_results
from app.services.translation_output import (
    extract_image_analysis,
    parse_numbered_output,
    parse_single_llm_output,
    valid_translation,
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
from app.utils.progress_tracker import ProgressConflictError

logger = logging.getLogger(__name__)


class TranslationOptions(TypedDict, total=False):
    """各条翻译路径和断点校验共用同一份请求参数。"""

    project_id: str | None
    source_lang: str | None
    target_lang: str | None
    rag_collection: str | None
    enable_rag: bool
    rag_threshold: float | None
    rag_top_k: int | None
    enable_web_search: bool
    web_search_dense_threshold: float | None
    enable_vision: bool
    use_tm_exact_match: bool


class _DialogContext(TypedDict):
    speakers: list[str | None]
    addressees: list[str | None] | None
    dialog_id: str | None
    scene_ids: list[str | None] | None
    relationship_stages: list[str | None] | None
    scene_tones: list[str | None] | None
    context_notes: list[str | None] | None


@dataclass(frozen=True)
class _References:
    rag: list[RAGSearchResult]
    web: list[WebSearchResult]
    web_triggered: bool | None
    warning: str | None = None


class _ResultMetadata(TypedDict):
    content_type: str
    terminology_used: list[dict]
    rag_references: list[dict] | None
    web_references: list[dict] | None
    web_search_triggered: bool | None
    image_analysis: str | None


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
    tag_rules: tuple[str, ...] = ()


def _use_inline_context(service: ProjectContextService | None) -> bool:
    """Legacy projects have no context pipeline. Preserve caller-supplied row notes."""
    return service is None or (
        isinstance(service, ProjectContextService) and service.mode == "off"
        and service.profile.profile_contract_version == 1
    )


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
        self._batch_context: _ProjectContext | None = None
        self._tracked_collections: tuple[str, ...] = ()
        self._revisions: dict[str, str] = {}

    def for_batch(self, options: TranslationOptions) -> TranslationPipeline:
        """Share provider clients, but pin the selected resources for this batch only."""
        context = self._resolve_project(
            options.get("project_id"),
            options.get("rag_collection"),
            source_lang=options.get("source_lang"),
            target_lang=options.get("target_lang"),
        )
        batch = copy(self)
        # load() replaces each index. A shallow snapshot keeps the old indices alive
        # even if an upload reloads the global service in place.
        batch._batch_context = replace(
            context,
            terminology_svc=copy(context.terminology_svc),
            style_guide_svc=copy(context.style_guide_svc),
        )
        if isinstance(batch.rag_svc, RAGService):
            bilingual = options.get("enable_rag") or options.get("use_tm_exact_match")
            collections = context.rag_collections if bilingual else ()
            # The project reference book can be used even when bilingual RAG is off.
            if batch.reference_corpus_svc is not None and context.reference_collection:
                collections = (*collections, context.reference_collection)
            batch._tracked_collections = tuple(dict.fromkeys(collections))
            batch._revisions = batch.rag_svc.revisions.snapshot(batch._tracked_collections)
        return batch

    def verify_revisions(self) -> None:
        """Reject a unit if its references might come from different corpus versions."""
        if self._tracked_collections and self.rag_svc.revisions.snapshot(self._tracked_collections) != self._revisions:
            raise ProgressConflictError("翻译期间语料库已更新，已保留此前进度，请更换 task_id 重译")

    @property
    def tag_rules(self) -> tuple[str, ...]:
        return self._batch_context.tag_rules if self._batch_context else ()

    @property
    def glossary_digest(self) -> str | None:
        svc = self._batch_context.terminology_svc if self._batch_context else self.terminology_svc
        return svc.digest

    def resource_digest(self, options: TranslationOptions) -> str:
        """Bind progress to effective generation settings, without storing prompt text."""
        ctx = self._batch_context
        if ctx is None:
            raise RuntimeError("尚未为任务选择翻译资源")
        llm_settings = getattr(self.llm_svc, "settings", None)
        rag_settings = getattr(self.rag_svc, "settings", None)
        resources = {
            "system": ctx.base_system,
            "style": ctx.style_guide_svc.get_rules(),
            "model": getattr(self.llm_svc, "model", None),
            "reference_collection": ctx.reference_collection,
            "reference_config": ctx.reference_config,
            "context": getattr(ctx.context_svc, "translation_digest", None),
        }
        if ctx.tag_rules:
            resources["tag_rules"] = ctx.tag_rules
        if llm_settings is not None:
            resources["generation"] = (llm_settings.llm_base_url, llm_settings.llm_temperature)
        bilingual = options.get("enable_rag") or options.get("use_tm_exact_match")
        if bilingual:
            resources["collections"] = ctx.rag_collections
        if self._revisions:
            resources["revisions"] = self._revisions
        if rag_settings is not None and (bilingual or self._tracked_collections):
            resources["qdrant"] = (rag_settings.qdrant_host, rag_settings.qdrant_port)
        if options.get("enable_rag"):
            embedder = getattr(self.rag_svc, "llm_svc", self.llm_svc)
            resources["embedding_model"] = getattr(embedder, "embedding_model", None)
            embed_settings = getattr(embedder, "settings", None)
            if embed_settings is not None:
                resources["embedding"] = (
                    embed_settings.embedding_base_url or embed_settings.llm_base_url,
                    embed_settings.embedding_dimensions,
                )
            resources["prefetch"] = (
                getattr(self.rag_svc, "dense_prefetch", None), getattr(self.rag_svc, "sparse_prefetch", None)
            )
            if options.get("rag_threshold") is None:
                resources["rag_threshold"] = getattr(self.rag_svc, "dense_threshold", None)
            if options.get("rag_top_k") is None:
                resources["rag_top_k"] = getattr(self.rag_svc, "top_k", None)
        if options.get("enable_web_search") and options.get("enable_rag"):
            resources["web"] = (ctx.allow_web_search, ctx.web_search_prefix, ctx.vision_system_prompt)
            if ctx.allow_web_search and self._web_search_active(True):
                resources["search"] = {
                    name: getattr(self.web_search_svc, name, None)
                    for name in ("endpoint", "count", "summary", "max_snippets", "snippet_max_chars")
                }
                if options.get("enable_vision"):
                    resources["vision"] = getattr(self.vision_svc, "model", None)
            if ctx.allow_web_search and options.get("web_search_dense_threshold") is None:
                resources["web_threshold"] = self.default_web_search_dense_threshold
        payload = json.dumps(resources, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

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

        project_ctx = self._batch_context or self._resolve_project(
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
                    protected_tokens=[protected_tokens or []],
                    collections=rag_collections,
                    tag_rules=project_ctx.tag_rules,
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

        refs = await self._collect_references(
            [source],
            project_ctx,
            term_matches,
            representative=source,
            enable_rag=enable_rag,
            threshold=rag_threshold,
            top_k=rag_top_k,
            enable_web_search=enable_web_search,
            web_search_dense_threshold=web_search_dense_threshold,
            enable_vision=enable_vision,
        )

        # Step 3: Prompt 组装
        row_context = {
            "speakers": [speaker], "addressees": [addressee], "scene_ids": [scene_id],
            "relationship_stages": [relationship_stage], "scene_tones": [scene_tone],
            "context_notes": [context_note],
        }
        if _use_inline_context(project_ctx.context_svc):
            profile_context = format_row_context(**row_context)
        else:
            profile_context = project_ctx.context_svc.render(
                [source], content_type=content_type.value, dialog_id=dialog_id,
                target_lang=project_ctx.target_lang, **row_context,
            )
            # Standalone dialog lines retain the same speaker label as multi-line dialog.
            if not profile_context and speaker and getattr(project_ctx.context_svc, "mode", None) == "off":
                profile_context = format_row_context(speakers=[speaker])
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
            refs.rag,
            content_type,
            web_refs=refs.web,
            style_guide_svc=project_ctx.style_guide_svc,
            base_system=project_ctx.base_system,
            target_lang=project_ctx.target_lang,
            project_context=project_context,
            tag_rules=project_ctx.tag_rules,
            protected_tokens=protected_tokens,
        )

        metadata = self._result_metadata(content_type, term_matches, refs)

        # Step 4: LLM 翻译
        try:
            raw = await self.llm_svc.translate(messages)
            translation, translation_reason = parse_single_llm_output(raw)
        except TranslationError as exc:
            return TranslationResult(
                source=source,
                translation=f"[ERROR: AI_FAIL] {source}",
                status="error",
                **metadata,
                error_msg=str(exc),
            )

        return self._generated_result(
            source, translation, translation_reason, refs.warning, protected_tokens, metadata, project_ctx.tag_rules
        )

    @staticmethod
    def _generated_result(
        source: str,
        translation: str,
        reason: str | None,
        warning: str | None,
        tokens: list[str] | None,
        metadata: _ResultMetadata,
        tag_rules: tuple[str, ...],
    ) -> TranslationResult:
        if not valid_translation(translation, tokens, source=source, tag_rules=tag_rules):
            return TranslationResult(
                source=source,
                translation=f"[ERROR: TAG_MISMATCH] {source}",
                status="error",
                error_msg="译文未按原样、数量和顺序保留受保护标记",
                **metadata,
            )
        return TranslationResult(
            source=source,
            translation=translation,
            translation_reason="；".join(filter(None, [reason, warning])) or None,
            status="success",
            **metadata,
        )

    # ---------- 整组路径 ----------

    async def translate_group(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]] | None = None,
        saved_results: list[TranslationResult | None] | None = None,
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
        return await self._translate_many(
            sources,
            dialog=None,
            protected_tokens=protected_tokens,
            saved_results=saved_results,
            content_type=content_type,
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
            use_tm_exact_match=use_tm_exact_match,
        )

    # ---------- 对话路径 ----------

    async def translate_dialog(
        self,
        sources: list[str],
        speakers: list[str | None],
        *,
        protected_tokens: list[list[str]] | None = None,
        saved_results: list[TranslationResult | None] | None = None,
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
        对话未锁定的句子统一返回 ``status=error``，等待人工检查，**不回退单句**——因为
        丢失上下文的单句译文质量反而更差。

        ``len(sources) == 1`` 时直接走 ``translate_single`` 路径。
        """
        if times is not None and len(times) != len(sources):
            raise ValueError("times 长度必须与 sources 一致")
        dialog = _DialogContext(
            speakers=speakers,
            addressees=addressees,
            dialog_id=dialog_id,
            scene_ids=scene_ids,
            relationship_stages=relationship_stages,
            scene_tones=scene_tones,
            context_notes=context_notes,
        )
        for name, values in dialog.items():
            if isinstance(values, list) and len(values) != len(sources):
                raise ValueError(f"{name} 长度必须与 sources 一致")
        return await self._translate_many(
            sources,
            dialog=dialog,
            times=times,
            protected_tokens=protected_tokens,
            saved_results=saved_results,
            content_type=content_type,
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
            use_tm_exact_match=use_tm_exact_match,
        )

    async def _translate_many(
        self,
        sources: list[str],
        *,
        dialog: _DialogContext | None,
        times: list[float | None] | None = None,
        protected_tokens: list[list[str]] | None,
        saved_results: list[TranslationResult | None] | None,
        content_type: ContentType | None,
        **options: Unpack[TranslationOptions],
    ) -> list[TranslationResult]:
        """模板组与对话共用检索和生成流程，分别选择提示词、编号规则与失败策略。"""
        if protected_tokens is not None and len(protected_tokens) != len(sources):
            raise ValueError("protected_tokens 长度必须与 sources 一致")
        if saved_results is not None and len(saved_results) != len(sources):
            raise ValueError("saved_results 长度必须与 sources 一致")
        if not sources:
            return []
        cleaned = [(source or "").strip() for source in sources]
        project_ctx = self._batch_context or self._resolve_project(
            options.get("project_id"),
            options.get("rag_collection"),
            source_lang=options.get("source_lang"),
            target_lang=options.get("target_lang"),
        )
        direct_results: list[TranslationResult | None] = [None] * len(sources)
        for i, saved in enumerate(saved_results or []):
            if saved is None:
                continue
            tokens = protected_tokens[i] if protected_tokens else None
            if (saved.status == "success" and saved.source.strip() == cleaned[i]
                    and valid_translation(saved.translation, tokens, source=cleaned[i], tag_rules=project_ctx.tag_rules)):
                direct_results[i] = saved.model_copy()
        if len(cleaned) == 1 or not all(cleaned):
            return await self._fallback_singles(
                sources,
                protected_tokens=protected_tokens,
                content_type=content_type,
                direct_results=direct_results if any(direct_results) else None,
                **(dialog or {}),
                **options,
            )

        enable_web_search = options.get("enable_web_search", False) and project_ctx.allow_web_search
        enable_rag = options.get("enable_rag", True)
        rag_collections = project_ctx.rag_collections
        pending = [i for i, row in enumerate(direct_results) if row is None]
        if options.get("use_tm_exact_match") and pending:
            hits = await self._resolve_tm_exact_matches(
                [cleaned[i] for i in pending],
                protected_tokens=[protected_tokens[i] for i in pending] if protected_tokens else None,
                collections=rag_collections,
                tag_rules=project_ctx.tag_rules,
                content_type=content_type,
                source_lang=project_ctx.source_lang,
                target_lang=project_ctx.target_lang,
            )
            for index, hit in zip(pending, hits, strict=True):
                direct_results[index] = hit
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
        row_terms = [project_ctx.terminology_svc.find_matches(src) for src in cleaned]
        term_matches = self._collect_terms(row_terms)

        template_hint = "" if dialog else common_template_repr(cleaned)
        refs = await self._collect_references(
            cleaned,
            project_ctx,
            term_matches,
            representative=template_hint or cleaned[0],
            enable_rag=enable_rag,
            threshold=options.get("rag_threshold"),
            top_k=options.get("rag_top_k"),
            enable_web_search=enable_web_search,
            web_search_dense_threshold=options.get("web_search_dense_threshold"),
            enable_vision=options.get("enable_vision", True),
        )

        profile_context = ""
        if not _use_inline_context(project_ctx.context_svc):
            profile_context = project_ctx.context_svc.render(
                cleaned, content_type=content_type.value, target_lang=project_ctx.target_lang,
                **(dialog or {}),
            )
        elif dialog:
            profile_context = format_row_context(
                addressees=dialog["addressees"], scene_ids=dialog["scene_ids"],
                relationship_stages=dialog["relationship_stages"], scene_tones=dialog["scene_tones"],
                context_notes=dialog["context_notes"],
            )
        reference_context = await self._reference_context(
            project_ctx,
            cleaned,
            term_matches,
            identity_values=dialog["speakers"] + (dialog["addressees"] or []) if dialog else None,
            scene_keys=[dialog["dialog_id"], *(dialog["scene_ids"] or [])] if dialog else None,
        )
        prompt_options = {
            "web_refs": refs.web,
            "style_guide_svc": project_ctx.style_guide_svc,
            "base_system": project_ctx.base_system,
            "target_lang": project_ctx.target_lang,
            "locked_tm_results": direct_results,
            "tag_rules": project_ctx.tag_rules,
            "project_context": self._join_context(profile_context, reference_context),
            "protected_tokens": protected_tokens,
        }
        if dialog:
            messages = build_dialog_messages(
                cleaned,
                dialog["speakers"],
                term_matches,
                refs.rag,
                content_type,
                dialog["dialog_id"],
                **prompt_options,
            )
        else:
            messages = build_group_messages(
                cleaned,
                term_matches,
                refs.rag,
                content_type,
                template_hint,
                **prompt_options,
            )

        shared = self._result_metadata(content_type, [], refs)
        row_metadata = [
            _ResultMetadata(**{**shared, "terminology_used": self._term_used_view(terms)})
            for terms in row_terms
        ]
        try:
            raw = await self.llm_svc.translate(messages)
        except TranslationError as exc:
            parsed = None
            error_code = "DIALOG_LLM_FAIL"
            error_msg = str(exc)
        else:
            parsed = parse_numbered_output(raw, expected=len(cleaned), times=times)
            error_code = "DIALOG_PARSE_FAIL"
            error_msg = f"对话整段输出解析失败（期望 {len(cleaned)} 行）"

        if parsed is None:
            if dialog is None:
                # 整组已做过一次 TM 查询。锁定行直接返回，其余行只重试生成。
                logger.warning("整组翻译或解析失败，回退单句 size=%d", len(cleaned))
                return await self._fallback_singles(
                    sources,
                    protected_tokens=protected_tokens,
                    content_type=content_type,
                    direct_results=direct_results,
                    **options,
                )
            logger.warning(
                "对话翻译失败 dialog_id=%s n=%d code=%s",
                dialog["dialog_id"],
                len(cleaned),
                error_code,
            )
            error_results = [
                TranslationResult(
                    source=src,
                    translation=f"[ERROR: {error_code}] {src}",
                    status="error",
                    error_msg=error_msg,
                    **metadata,
                )
                for src, metadata in zip(cleaned, row_metadata, strict=True)
            ]
            return merge_exact_results(direct_results, error_results)

        results = []
        for i, (translation, reason) in enumerate(parsed):
            direct = direct_results[i]
            results.append(direct if direct is not None else self._generated_result(
                cleaned[i], translation, reason, refs.warning,
                protected_tokens[i] if protected_tokens else None, row_metadata[i], project_ctx.tag_rules,
            ))
        return results

    def _result_metadata(
        self,
        content_type: ContentType,
        terms: list[TermEntry],
        refs: _References,
    ) -> _ResultMetadata:
        return _ResultMetadata(
            content_type=content_type.value,
            terminology_used=self._term_used_view(terms),
            rag_references=self._refs_view(refs.rag),
            web_references=self._web_view(refs.web),
            web_search_triggered=refs.web_triggered,
            image_analysis=extract_image_analysis(refs.web),
        )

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
            # An explicit collection overrides subscriptions. None falls back, [] opts out.
            selected, reference = resolve_project_collections(
                None if rag_collection else profile.rag_library_ids,
                rag_collection or profile.qdrant_collection,
                getattr(profile, "reference_qdrant_collection", None),
            )
            return _ProjectContext(
                terminology_svc=self.project_resources.terminology(
                    project_id,
                    target_lang=resolved_target,
                ),
                style_guide_svc=self.project_resources.style_guide(project_id, target_lang=resolved_target),
                rag_collections=tuple(selected),
                base_system=base_system_for_project(active_profile, prompt_notes),
                source_lang=resolved_source,
                target_lang=resolved_target,
                web_search_prefix=profile.web_search_prefix,
                allow_web_search=profile.allow_web_search,
                vision_system_prompt=profile.vision_system_prompt,
                context_svc=self.project_resources.project_context(project_id),
                reference_collection=reference,
                reference_config=getattr(profile, "reference_context", {}) or {},
                tag_rules=tuple(getattr(profile, "tag_rules", ())),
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
            terminology_svc=self.terminology_svc.for_pair(resolved_source, resolved_target),
            style_guide_svc=self.style_guide_svc,
            # 没有项目档案（旧全局状态）时沿用改造前的语义：显式 rag_collection 优先，
            # 否则用 RAGService 的默认 collection。过去是传 collection=None 让
            # RAGService 自己回落默认库，多库改造后没有这个隐式回落了，所以在构造
            # context 时就把默认库显式写进来，保持等价。
            rag_collections=tuple(resolve_collections(None, rag_collection or self.rag_svc.collection)),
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
            logger.exception("项目参考语料检索失败，跳过 type=%s", type(exc).__name__, exc_info=False,
                             extra={"exception_stack": safe_exception_stack(exc)})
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
    ) -> tuple[list[RAGSearchResult], RAGDiagnostics | None]:
        """跨库合并参考，取最高 dense 分数并累加 sparse 命中数。

        部分库出错时保留可用译例，但没有足够信息判断所有库均为弱召回。
        """
        return await search_libraries(
            self.rag_svc, query, collections, threshold=threshold, top_k=top_k,
            source_lang=source_lang, target_lang=target_lang, diagnostics=True,
        )

    async def _resolve_tm_exact_matches(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]] | None,
        tag_rules: tuple[str, ...],
        collections: tuple[str, ...],
        content_type: ContentType | None,
        source_lang: str | None,
        target_lang: str | None,
    ) -> list[TranslationResult | None]:
        """各库并发查询，逐行按勾选顺序选取首个通过原文和标记验证的译文。"""
        if not collections:
            return [None] * len(sources)

        async def lookup(collection: str) -> list[TranslationResult | None]:
            return await self.tm_exact_match_resolver.resolve_many(
                sources, collection=collection, content_type=content_type,
                source_lang=source_lang, target_lang=target_lang, protected_tokens=protected_tokens,
                tag_rules=tag_rules,
            )

        if len(collections) == 1:
            return await lookup(collections[0])
        results = await asyncio.gather(*(lookup(name) for name in dict.fromkeys(collections)))
        return [
            next((row for row in candidates if row is not None), None)
            for candidates in zip(*results, strict=True)
        ]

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
        matched = resolve_content_type(hint)
        if matched is not None:
            return matched
        sg = style_guide_svc or self.style_guide_svc
        if not sg.loaded:
            return ContentType.UNKNOWN
        messages = sg.build_classification_messages(source)
        raw = await self.llm_svc.classify(messages)
        return resolve_content_type(raw) or ContentType.UNKNOWN

    @staticmethod
    def _collect_terms(row_terms: list[list[TermEntry]]) -> list[TermEntry]:
        """Only collapse identical candidates repeated across source lines."""
        unique = {}
        for terms in row_terms:
            for term in terms:
                key = (term.source, term.target, term.category, term.notes, term.table)
                unique.setdefault(key, term)
        return list(unique.values())

    async def _collect_references(
        self,
        sources: list[str],
        project: _ProjectContext,
        term_matches: list[TermEntry],
        *,
        representative: str,
        enable_rag: bool,
        threshold: float | None,
        top_k: int | None,
        enable_web_search: bool,
        web_search_dense_threshold: float | None,
        enable_vision: bool,
    ) -> _References:
        """每个不同的原句只查一次。代表句的诊断随检索返回，模板本身不作译例。"""
        triggered = False if enable_web_search else None
        if not enable_rag:
            return _References([], [], triggered)

        queries = dict.fromkeys(sources)
        failed_collections: list[str] = []
        diagnose = not term_matches and self._web_search_active(enable_web_search)

        async def search(query: str) -> tuple[list[RAGSearchResult], RAGDiagnostics | None]:
            if diagnose and query == representative:
                return await self._search_with_diagnostics_multi(
                    query,
                    collections=project.rag_collections,
                    threshold=threshold,
                    top_k=top_k if query in queries else 1,
                    source_lang=project.source_lang,
                    target_lang=project.target_lang,
                )
            rows = await self.rag_svc.search_collections(
                query,
                project.rag_collections,
                failures=failed_collections,
                threshold=threshold,
                top_k=top_k,
                source_lang=project.source_lang,
                target_lang=project.target_lang,
            )
            return rows, None

        searches = list(queries)
        if diagnose and representative not in queries:
            searches.append(representative)
        outcomes = await asyncio.gather(*(search(q) for q in searches), return_exceptions=True)
        by_query: dict[str, list[RAGSearchResult]] = {}
        diag = None
        for query, outcome in zip(searches, outcomes, strict=True):
            if isinstance(outcome, Exception):
                logger.warning("参考检索失败 chars=%d type=%s", len(query), type(outcome).__name__)
                continue
            if isinstance(outcome, BaseException):
                raise outcome
            rows, diagnostics = outcome
            if diagnostics is not None:
                diag = diagnostics
            if query in queries:
                by_query[query] = rows

        warning = None
        if not by_query:
            warning = "参考资料读取失败，本次未使用资料参考"
        elif failed_collections or len(by_query) < len(queries) or (diagnose and diag is None):
            warning = "部分参考资料读取失败"

        web_refs: list[WebSearchResult] = []
        # 仅成功得到弱召回诊断才允许外搜。超时、异常和关闭检索都不能代替诊断。
        if diag is not None and warning is None:
            web_refs, triggered = await self._maybe_web_search(
                representative,
                term_matches=term_matches,
                diag=diag,
                enable_web_search=enable_web_search,
                user_threshold=web_search_dense_threshold,
                enable_vision=enable_vision,
                web_search_prefix=project.web_search_prefix,
                vision_system_prompt=project.vision_system_prompt,
            )
        if len(sources) == 1:
            return _References(by_query.get(sources[0], []), web_refs, triggered, warning)

        # 按原句顺序合并，确保同分结果不受并发完成次序、是否启用诊断影响。
        candidates = [ref for query in queries for ref in by_query.get(query, [])]
        cap = 2 * (top_k if top_k is not None else self.rag_svc.top_k)
        return _References(rank_references(candidates, cap), web_refs, triggered, warning)

    async def _fallback_singles(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]] | None = None,
        content_type: ContentType | None = None,
        direct_results: list[TranslationResult | None] | None = None,
        speakers: list[str | None] | None = None,
        addressees: list[str | None] | None = None,
        dialog_id: str | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
        **options: Unpack[TranslationOptions],
    ) -> list[TranslationResult]:
        out: list[TranslationResult] = []
        token_lists = protected_tokens or [[] for _ in sources]
        if direct_results is not None:
            options["use_tm_exact_match"] = False
        for index, (src, tokens) in enumerate(zip(sources, token_lists, strict=True)):
            direct = direct_results[index] if direct_results is not None else None
            if direct is not None:
                out.append(direct)
                continue
            out.append(
                await self.translate_single(
                    src,
                    protected_tokens=tokens,
                    content_type=content_type,
                    **options,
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


__all__ = ["TranslationOptions", "TranslationPipeline"]
