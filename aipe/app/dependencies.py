from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException, Request

from app.config import Settings, get_settings
from app.services.batch_processor import BatchProcessor
from app.services.chat_service import ChatService
from app.services.llm_service import LLMService
from app.services.project_service import (
    ProjectResourceManager,
    get_project_resource_manager,
)
from app.services.rag_library_service import RAGLibraryRegistry
from app.services.rag_service import (
    RAGService,
    close_rag_service,
    get_rag_service,
    reset_rag_service,
)
from app.services.reference_corpus_service import ReferenceCorpusService
from app.services.style_guide_service import (
    StyleGuideService,
    get_style_guide_service,
)
from app.services.terminology_service import (
    TerminologyService,
    get_terminology_service,
)
from app.services.translation_pipeline import TranslationPipeline
from app.services.vision_service import VisionService
from app.services.web_search_service import WebSearchService

SettingsDep = Depends(get_settings)


def check_collection_binding(registry: RAGLibraryRegistry, collection: str) -> None:
    """Call under the collection lease. Search and automatic adoption exclude deleted libraries."""
    if collection in registry.deleted_collections():
        raise HTTPException(409, detail={
            "code": "rag_collection_deleted",
            "message": "该语料库已删除，请使用新的集合名称",
        })


async def check_upload_fields(request: Request) -> None:
    """Each AIPE upload accepts one file and scalar options. Do not silently pick the last one."""
    # FastAPI has cached the parsed form before resolving the upload dependencies.
    for fields in (request.query_params, await request.form()):
        if len(fields) != len(fields.multi_items()):
            raise HTTPException(422, detail="上传请求包含重复字段，请逐个文件提交并核对参数")


@lru_cache
def _build_llm_service() -> LLMService:
    return LLMService(get_settings())


def get_llm_service() -> LLMService:
    """LLMService 全局单例。配置变更需重启服务。"""
    return _build_llm_service()


@lru_cache
def _build_chat_service() -> ChatService:
    return ChatService(
        get_settings(),
        get_llm_service(),
        get_project_resource_manager(),
    )


def get_chat_service() -> ChatService:
    return _build_chat_service()


@lru_cache
def _build_web_search_service() -> WebSearchService:
    return WebSearchService(get_settings())


def get_web_search_service() -> WebSearchService:
    """WebSearchService 全局单例（包含本地缓存与 in-flight 去重）。"""
    return _build_web_search_service()


@lru_cache
def _build_vision_service() -> VisionService:
    return VisionService(get_settings())


def get_vision_service() -> VisionService:
    """VisionService 全局单例（含进程内图片 URL 内存缓存）。"""
    return _build_vision_service()


@lru_cache
def _build_reference_corpus_service() -> ReferenceCorpusService:
    return ReferenceCorpusService(get_settings())


def get_reference_corpus_service() -> ReferenceCorpusService:
    return _build_reference_corpus_service()


@lru_cache
def _build_pipeline() -> TranslationPipeline:
    settings = get_settings()
    return TranslationPipeline(
        terminology_svc=get_terminology_service(),
        rag_svc=get_rag_service(),
        style_guide_svc=get_style_guide_service(),
        llm_svc=get_llm_service(),
        web_search_svc=get_web_search_service(),
        web_search_dense_threshold=settings.web_search_dense_threshold,
        vision_svc=get_vision_service(),
        project_resources=get_project_resource_manager(),
        reference_corpus_svc=get_reference_corpus_service(),
    )


def get_translation_pipeline() -> TranslationPipeline:
    """TranslationPipeline 全局单例。"""
    return _build_pipeline()


@lru_cache
def _build_batch_processor() -> BatchProcessor:
    return BatchProcessor(get_translation_pipeline(), get_settings())


def get_batch_processor() -> BatchProcessor:
    """BatchProcessor 全局单例。"""
    return _build_batch_processor()


# 持有 httpx / Qdrant 连接、aclose() 有意义的构造器。
_CLOSABLE_SERVICE_BUILDERS = (
    _build_web_search_service,
    _build_reference_corpus_service,
    _build_vision_service,
    _build_llm_service,
)

# 全部会捕获 Settings 的服务构造器。运行时热更新与关闭流程都以这份清单为准，
# 避免新增服务时只改了其中一处。
_RUNTIME_SERVICE_BUILDERS = _CLOSABLE_SERVICE_BUILDERS + (
    _build_chat_service,
    _build_pipeline,
    _build_batch_processor,
)


def reset_runtime_caches() -> None:
    """清空 settings 与全部服务单例缓存，使下次调用按新配置重建。

    必须在把新值写进 ``os.environ`` 之后调用（见 ``app.services.runtime_config``）。

    为什么必须连服务构造器一起清：``get_settings()`` 只是配置的来源，真正被业务链路
    使用的是构造时就把 Settings 拷进实例字段的服务对象（``LLMService.model``、
    ``VisionService.model``、``BatchProcessor`` 里的并发参数……）。这些构造器同样是
    ``@lru_cache``，只清 settings 的话，接口会报出「新模型」，而翻译/对话/视觉仍在用
    旧实例里的旧值 —— 现象是「改了没生效」，比不支持热更新更难排查。

    取舍：这里只清缓存，**不** ``await aclose()`` 旧实例。热更新发生在服务运行中，
    旧实例可能仍被在飞请求持有，同步关闭会让这些请求直接失败。旧实例失去缓存引用后
    由 GC 回收，其 httpx / Qdrant client 随之关闭。代价是切换后的一小段时间里新旧两套
    连接池并存（各数十条连接），单实例 AIPE 可以承受；也更不会出现「旧 client 被关闭
    后，在飞请求报 ClosedResourceError」这种更难定位的故障。
    """
    get_settings.cache_clear()
    for builder in _RUNTIME_SERVICE_BUILDERS:
        builder.cache_clear()
    # RAGService 不是 lru_cache 而是模块级单例，且持有构造时的 LLMService
    # （embedding 调用走它），所以 EMBEDDING_* 变更必须连它一起丢弃。
    reset_rag_service()


async def close_runtime_services() -> None:
    await close_rag_service()
    for builder in _CLOSABLE_SERVICE_BUILDERS:
        if builder.cache_info().currsize:
            await builder().aclose()
        builder.cache_clear()
    _build_batch_processor.cache_clear()
    _build_pipeline.cache_clear()
    _build_chat_service.cache_clear()


__all__ = [
    "BatchProcessor",
    "ChatService",
    "LLMService",
    "ProjectResourceManager",
    "RAGService",
    "ReferenceCorpusService",
    "Settings",
    "SettingsDep",
    "StyleGuideService",
    "TerminologyService",
    "TranslationPipeline",
    "VisionService",
    "WebSearchService",
    "check_upload_fields",
    "close_runtime_services",
    "get_batch_processor",
    "get_chat_service",
    "get_llm_service",
    "get_project_resource_manager",
    "get_rag_service",
    "get_reference_corpus_service",
    "get_settings",
    "get_style_guide_service",
    "get_terminology_service",
    "get_translation_pipeline",
    "get_vision_service",
    "get_web_search_service",
    "reset_runtime_caches",
]
