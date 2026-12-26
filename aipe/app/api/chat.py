from __future__ import annotations

import json
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.dependencies import get_chat_service
from app.errors import TranslationError
from app.observability import get_request_id
from app.schemas.chat import ChatStreamRequest
from app.services.chat_service import ChatService
from app.services.languages import LanguageContractError
from app.services.project_service import ProjectProfileError

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/stream", summary="内部 Chat 流式生成")
async def chat_stream(
    request: ChatStreamRequest,
    service: Annotated[ChatService, Depends(get_chat_service)],
) -> StreamingResponse:
    try:
        prepared = service.prepare(request)
    except ProjectProfileError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "chat_project_not_found", "message": "AIPE 项目档案不存在"},
        ) from exc
    except LanguageContractError as exc:
        raise HTTPException(status_code=409, detail=exc.to_detail()) from exc

    async def events():
        yield _sse(
            {
                "type": "meta",
                "mode": prepared.mode,
                "provider": prepared.provider,
                "model": prepared.model,
                "provider_content": prepared.provider_content,
                "prompt_version": "chat-v1",
            }
        )
        emitted = False
        try:
            async for chunk in service.stream(request, prepared):
                emitted = True
                yield _sse({"type": "chunk", "content": chunk})
            if not emitted:
                raise RuntimeError("chat provider returned no content")
            yield _sse({"type": "done"})
        except (TranslationError, RuntimeError, OSError, ValueError) as exc:
            logger.error(
                "chat_generation_failed error_type=%s",
                type(exc).__name__,
                extra={"event": "chat_generation_failed", "error_code": "chat_generation_failed"},
            )
            yield _sse(
                {
                    "type": "error",
                    "code": "chat_generation_failed",
                    "message": "对话生成失败",
                    "request_id": get_request_id(),
                }
            )

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
