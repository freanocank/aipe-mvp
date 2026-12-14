from fastapi import APIRouter

from app.api import (
    chat,
    config,
    health,
    knowledge_base,
    projects,
    rag,
    style_guide,
    term_workbench,
    terminology,
    translate,
    web_search,
)

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(health.router)
api_router.include_router(config.router)
api_router.include_router(chat.router)
api_router.include_router(projects.router)
api_router.include_router(translate.router)
api_router.include_router(terminology.router)
api_router.include_router(term_workbench.router)
api_router.include_router(rag.router)
api_router.include_router(knowledge_base.router)
api_router.include_router(style_guide.router)
api_router.include_router(web_search.router)
