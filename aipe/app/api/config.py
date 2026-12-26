"""运行时配置接口：免重建容器地改模型 / 网关 / 开关（缺口分析方案 B）。

- ``GET /config``：只读，返回当前有效配置 + 每项来源，密钥脱敏；不需要 token。
- ``PUT /config``：校验 → 持久化 → 热更新，立即对新请求生效。
- ``DELETE /config``：清除全部覆盖，回到 ``.env`` / 代码默认值。

写操作 fail closed：``CONFIG_ADMIN_TOKEN`` 未配置时一律 503（绝不允许「没配 token 就等于
谁都能改线上模型」），配了但请求头缺失 / 不匹配返回 401。鉴权用的是进程启动时读入的
``Settings.config_admin_token``，且该键不在运行时可改白名单里，不能通过本接口自提权。

代价与取舍（与 ``reset_runtime_caches`` 一致）：热更新只清缓存、不 ``aclose()`` 旧服务，
切换瞬间在飞请求仍用旧模型，之后的新请求用新模型；旧连接由 GC 回收。
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Header, HTTPException, Request, status

from app.config import get_settings
from app.schemas.config import ConfigResponse, ConfigUpdateRequest
from app.services.runtime_config import (
    ConfigKeyNotAllowed,
    ConfigValueInvalid,
    clear_overrides,
    config_snapshot,
    set_overrides,
)
from app.utils.text_utils import read_strict_json

router = APIRouter(tags=["config"])

_WRITE_DISABLED_MESSAGE = (
    "运行时配置写入未启用：AIPE 的环境变量 CONFIG_ADMIN_TOKEN 为空。"
    "在 backend/.env 里加一行 CONFIG_ADMIN_TOKEN=<足够长的随机串> 并重建容器"
    "（docker compose up -d aipe）后，写接口才接受 X-Admin-Token 请求头。"
)


def _config_error(status_code: int, exc: ConfigValueInvalid | ConfigKeyNotAllowed) -> HTTPException:
    """把服务层校验错误映射成统一错误体（detail + error.code/message）。"""
    return HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": str(exc)},
    )


def _require_admin_token(token: str | None) -> None:
    """写操作闸门：未配置 → 503；缺失 / 不匹配 → 401。"""
    expected = get_settings().config_admin_token
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "config_write_disabled", "message": _WRITE_DISABLED_MESSAGE},
        )
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "config_admin_token_required",
                "message": "缺少 X-Admin-Token 请求头",
            },
        )
    # 定长比较：避免通过响应时间逐字节猜 token。
    if not secrets.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "config_admin_token_invalid",
                "message": "X-Admin-Token 与 CONFIG_ADMIN_TOKEN 不匹配",
            },
        )


@router.get("/config", response_model=ConfigResponse, summary="查询当前有效配置")
async def read_config() -> ConfigResponse:
    return ConfigResponse(**config_snapshot())


@router.put("/config", response_model=ConfigResponse, summary="更新运行时配置（热更新）")
async def update_config(
    req: ConfigUpdateRequest,
    request: Request,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> ConfigResponse:
    _require_admin_token(x_admin_token)
    try:
        read_strict_json(await request.body())
    except ValueError as exc:
        raise HTTPException(422, detail="配置含重复字段或无效的 JSON 值") from exc
    try:
        set_overrides(req.values)
    except ConfigKeyNotAllowed as exc:
        raise _config_error(status.HTTP_400_BAD_REQUEST, exc) from exc
    except ConfigValueInvalid as exc:
        raise _config_error(status.HTTP_422_UNPROCESSABLE_CONTENT, exc) from exc
    return ConfigResponse(**config_snapshot())


@router.delete("/config", response_model=ConfigResponse, summary="清除运行时覆盖")
async def delete_config(
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> ConfigResponse:
    _require_admin_token(x_admin_token)
    clear_overrides()
    return ConfigResponse(**config_snapshot())
