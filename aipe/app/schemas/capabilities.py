from typing import Literal

from pydantic import BaseModel

from app import __version__

SERVICE_NAME = "yanyun-ai-translate"
API_VERSION = "1.2.0"
CAPABILITY_SCHEMA_VERSION = "1.0.0"


class HealthResponse(BaseModel):
    engine_version: str = __version__
    status: Literal["ok"] = "ok"
    service: Literal["yanyun-ai-translate"] = SERVICE_NAME
    version: Literal["1.2.0"] = API_VERSION
    capabilities_url: Literal["/api/v1/capabilities"] = "/api/v1/capabilities"
    chat_mode: Literal["provider", "demo"] = "demo"


class ScopedRAGCapability(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    method: Literal["POST"] = "POST"
    path: Literal["/api/v1/rag/search"] = "/api/v1/rag/search"
    scopes: list[Literal["global", "project", "special"]] = [
        "global",
        "project",
        "special",
    ]
    server_resolved_collection: Literal[True] = True
    legacy_unscoped_collection: Literal[True] = True


class WebSearchCapability(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    method: Literal["POST"] = "POST"
    path: Literal["/api/v1/web-search"] = "/api/v1/web-search"
    providers: list[Literal["bocha"]] = ["bocha"]
    project_aware: Literal[True] = True


class KnowledgeBaseCapability(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    upload_path: Literal["/api/v1/kb/upload"] = "/api/v1/kb/upload"
    list_path: Literal["/api/v1/kb/list"] = "/api/v1/kb/list"
    search_path: Literal["/api/v1/kb/search"] = "/api/v1/kb/search"
    types: list[Literal["game", "l10n"]] = ["game", "l10n"]
    scopes: list[Literal["project_rag", "game_kb", "l10n_kb"]] = [
        "project_rag",
        "game_kb",
        "l10n_kb",
    ]
    grouped_results: Literal[True] = True
    configurable_priority: Literal[True] = True


class ChatCapability(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    method: Literal["POST"] = "POST"
    stream_path: Literal["/api/v1/chat/stream"] = "/api/v1/chat/stream"
    prompt_owner: Literal["aipe"] = "aipe"
    provider_owner: Literal["aipe"] = "aipe"
    supports_demo: Literal[True] = True


class CapabilitySet(BaseModel):
    chat: ChatCapability
    scoped_rag: ScopedRAGCapability
    web_search: WebSearchCapability
    knowledge_bases: KnowledgeBaseCapability


class CapabilitiesResponse(BaseModel):
    schema_version: Literal["1.0.0"] = CAPABILITY_SCHEMA_VERSION
    service: Literal["yanyun-ai-translate"] = SERVICE_NAME
    api_version: Literal["1.2.0"] = API_VERSION
    capabilities: CapabilitySet


__all__ = [
    "API_VERSION",
    "CAPABILITY_SCHEMA_VERSION",
    "SERVICE_NAME",
    "CapabilitiesResponse",
    "CapabilitySet",
    "ChatCapability",
    "HealthResponse",
    "KnowledgeBaseCapability",
    "ScopedRAGCapability",
    "WebSearchCapability",
]
