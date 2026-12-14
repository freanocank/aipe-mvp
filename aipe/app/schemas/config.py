"""运行时配置接口（``/api/v1/config``）的请求 / 响应 schema。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# 覆盖值以原生 JSON 类型传递：字符串（模型名 / 地址 / 密钥）、数字（温度、超时、维度）、
# 布尔（Web 搜索开关）。具体类型与边界由 app.services.runtime_config 的白名单校验决定。
ConfigValue = str | int | float | bool | None


class ConfigUpdateRequest(BaseModel):
    """PUT /config 请求体。

    只覆盖请求里出现的键（增量合并），未出现的键保留原有覆盖值；要整体清空用 DELETE。
    """

    values: dict[str, Any] = Field(
        ...,
        min_length=1,
        description="要覆盖的配置键值；键必须在运行时白名单内",
    )


class ConfigResponse(BaseModel):
    """当前有效配置 + 每项来源。密钥只露后 4 位，不会返回明文。"""

    values: dict[str, ConfigValue] = Field(
        ..., description="当前有效配置（已应用覆盖值），密钥脱敏为 **** 加后 4 位"
    )
    provenance: dict[str, Literal["override", "env", "default"]] = Field(
        ...,
        description="每个键的来源：override=运行时覆盖，env=环境变量或 .env，default=代码默认值",
    )
    overridden_keys: list[str] = Field(
        default_factory=list, description="当前生效的运行时覆盖键"
    )
    overrides_file: str = Field(..., description="覆盖值落盘路径")
    write_enabled: bool = Field(
        ..., description="是否已配置 CONFIG_ADMIN_TOKEN（false 时 PUT / DELETE 返回 503）"
    )
