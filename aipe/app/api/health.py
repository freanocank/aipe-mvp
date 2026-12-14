from fastapi import APIRouter

from app.config import get_settings
from app.schemas.capabilities import (
    CapabilitiesResponse,
    CapabilitySet,
    ChatCapability,
    HealthResponse,
    KnowledgeBaseCapability,
    ScopedRAGCapability,
    WebSearchCapability,
)

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="健康检查")
async def health() -> HealthResponse:
    return HealthResponse(chat_mode="provider" if get_settings().llm_api_key else "demo")


@router.get("/health/live", response_model=HealthResponse, summary="存活检查")
async def liveness() -> HealthResponse:
    return await health()


@router.get("/health/ready", response_model=HealthResponse, summary="就绪检查")
async def readiness() -> HealthResponse:
    return await health()


@router.get(
    "/capabilities",
    response_model=CapabilitiesResponse,
    summary="查询稳定能力契约",
)
async def capabilities() -> CapabilitiesResponse:
    return CapabilitiesResponse(
        capabilities=CapabilitySet(
            chat=ChatCapability(),
            scoped_rag=ScopedRAGCapability(),
            web_search=WebSearchCapability(),
            knowledge_bases=KnowledgeBaseCapability(),
        )
    )
