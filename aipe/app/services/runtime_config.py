"""运行时配置覆盖：白名单键的热更新、落盘与来源追踪（缺口分析方案 B）。

背景（缺口 5.1 / 5.2）：AIPE 的模型配置只存在于服务器 ``.env``，容器环境变量在
创建时固定，``docker compose restart`` 不会重读 ``env_file``，改一次模型必须
``docker compose up -d api`` 重建容器。本模块给出一条免重建的通道：

- 只有 ``ALLOWED_KEYS`` 里的键可以改，其余一律拒绝。故意不含 ``QDRANT_*`` / ``*_DIR`` /
  端口 / ``AUTH_*`` / ``CONFIG_ADMIN_TOKEN``：它们要么需要重启才真正生效，要么会把服务
  指向错误的存储或自己给自己提权，属于「能改反而更危险」的一类。
- 覆盖值以原生 JSON 类型落盘到 ``<data_dir>/runtime_config.json``，写入用临时文件 +
  ``os.replace`` 原子替换，避免重启时读到写了一半的文件。
- 应用覆盖 = 写进 ``os.environ`` + ``reset_runtime_caches()``。pydantic-settings 的环境
  变量优先级高于 ``.env``，所以覆盖值真的会赢；而缓存必须连服务单例一起清，只清
  ``get_settings()`` 会出现「接口说改了、链路还在用旧模型」（详见 dependencies 注释）。
- 校验不通过直接抛错：不写盘、不改 ``os.environ``、不动内存状态，旧配置继续生效。
- 每个键记录来源 ``override`` / ``env`` / ``default``，便于判断线上生效值来自哪里。

独立后端的 Compose 将整个 ``./data`` 挂载到 ``/app/data``。覆盖值随目录持久化，
其中可能包含密钥，不能随项目资源分发。

取舍（与 ``dependencies.reset_runtime_caches`` 一致）：热更新**不** ``aclose()`` 旧服务实例，
旧 httpx / Qdrant 连接交给 GC。代价是切换后短时间内新旧两套连接池并存，换来的是在飞请求
不会因为「client 被关掉」而失败 —— 热更新本身必须比一次重启更温和，否则没人敢用。
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from app.config import Settings, get_settings
from app.dependencies import reset_runtime_caches

logger = logging.getLogger(__name__)

OVERRIDE_FILENAME = "runtime_config.json"

Provenance = Literal["override", "env", "default"]


@dataclass(frozen=True)
class _KeySpec:
    """单个白名单键的类型与边界。

    ``hint`` 直接写进错误信息：错误要能告诉运维「该填什么」，但不能回显实际取值
    （取值可能是 API Key，日志与响应里都不允许出现）。
    """

    kind: Literal["str", "url", "bool", "int", "float"]
    hint: str
    min_value: float | None = None
    max_value: float | None = None
    exclusive_min: bool = False
    allow_empty: bool = False
    max_length: int = 512


# 白名单即本字典的键，顺序与取值规范一一对应，不存在「白名单有、规范缺」的漏项。
# 键名一律是 Settings 字段名的大写形式（见 _field_name）。
_KEY_SPECS: dict[str, _KeySpec] = {
    "LLM_MODEL": _KeySpec(kind="str", hint="非空的模型名"),
    "LLM_BASE_URL": _KeySpec(
        kind="url", hint="以 http:// 或 https:// 开头的网关地址"
    ),
    "LLM_API_KEY": _KeySpec(kind="str", hint="字符串", allow_empty=True),
    "LLM_TEMPERATURE": _KeySpec(
        kind="float", hint="0~2 之间的数字", min_value=0.0, max_value=2.0
    ),
    "LLM_TIMEOUT": _KeySpec(
        kind="float",
        hint="大于 0 且不超过 3600 的秒数",
        min_value=0.0,
        max_value=3600.0,
        exclusive_min=True,
    ),
    "LLM_MAX_RETRIES": _KeySpec(
        kind="int", hint="0~20 之间的整数", min_value=0, max_value=20
    ),
    "EMBEDDING_MODEL": _KeySpec(kind="str", hint="非空的模型名"),
    "EMBEDDING_BASE_URL": _KeySpec(
        kind="url", hint="以 http:// 或 https:// 开头的网关地址"
    ),
    "EMBEDDING_API_KEY": _KeySpec(kind="str", hint="字符串", allow_empty=True),
    "EMBEDDING_DIMENSIONS": _KeySpec(
        kind="int",
        hint="1~65536 之间的整数（Qdrant 单向量维度上限）",
        min_value=1,
        max_value=65536,
    ),
    # 空字符串是合法值：含义是「与主 LLM 同源」，VisionService 会回落到 llm_model。
    "VISION_MODEL": _KeySpec(
        kind="str", hint="模型名或空字符串（空=复用 llm_model）", allow_empty=True
    ),
    "WEB_SEARCH_ENABLED": _KeySpec(kind="bool", hint="true 或 false"),
    "BOCHA_API_KEY": _KeySpec(kind="str", hint="字符串", allow_empty=True),
}

ALLOWED_KEYS: tuple[str, ...] = tuple(_KEY_SPECS)

# 读了就必须脱敏的键：GET /config 无需 token，绝不能把明文密钥发出去。
SECRET_KEYS: frozenset[str] = frozenset(
    {"LLM_API_KEY", "EMBEDDING_API_KEY", "BOCHA_API_KEY"}
)

_MISSING_FIELDS = [key for key in _KEY_SPECS if key.lower() not in Settings.model_fields]
if _MISSING_FIELDS:  # pragma: no cover - 白名单与 Settings 脱节时在导入期就暴露
    raise RuntimeError(f"运行时配置白名单在 Settings 中没有对应字段: {_MISSING_FIELDS}")

# 内存中的覆盖集合（与覆盖文件内容保持一致）。覆盖值只由低频人工 PUT / DELETE 改写，
# 但「读 → 合并 → 落盘 → 更新内存」必须整体互斥，否则并发写会丢键。
_overrides: dict[str, Any] = {}
_lock = Lock()

# 覆盖值写进 os.environ 之前，被它遮住的真实环境变量值（docker env 注入的那些）。
# 摘除覆盖时必须放回去，否则 DELETE 会把容器传入的 LLM_MODEL 一并删掉，
# 「回到 .env / 环境变量」会静默退化成「回到代码默认值」。
_shadowed_env: dict[str, str] = {}


class RuntimeConfigError(Exception):
    """运行时配置无法应用。``code`` 供接口层映射 HTTP 状态码与统一错误体。"""

    code = "config_invalid"

    def __init__(self, message: str, *, invalid_keys: Iterable[str] = ()) -> None:
        self.invalid_keys = tuple(invalid_keys)
        super().__init__(message)


class ConfigKeyNotAllowed(RuntimeConfigError):
    """请求里出现白名单以外的键。"""

    code = "config_key_not_allowed"


class ConfigValueInvalid(RuntimeConfigError):
    """白名单键的取值不合法（类型错、越界、空值等）。"""

    code = "config_value_invalid"


def _field_name(key: str) -> str:
    """白名单键 → Settings 字段名（大写环境变量名的小写形式）。"""
    return key.lower()


def overrides_path(settings: Settings | None = None) -> Path:
    """覆盖文件路径：``<data_dir>/runtime_config.json``。"""
    base = settings if settings is not None else get_settings()
    return Path(base.data_dir) / OVERRIDE_FILENAME


def _to_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    return None


def _to_number(raw: Any, spec: _KeySpec) -> int | float | None:
    """按 spec.kind 转换数字。bool 是 int 的子类，必须显式排除。"""
    if isinstance(raw, bool):
        return None
    if spec.kind == "int":
        if isinstance(raw, int):
            return raw
        if isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
            return int(raw.strip())
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, str):
        try:
            return float(raw.strip())
        except ValueError:
            return None
    return None


def _coerce(key: str, spec: _KeySpec, raw: Any) -> Any:
    """校验并规范化单个键；非法时抛 ``ConfigValueInvalid``。

    错误信息只含键名与要求，不回显取值 —— 取值可能是密钥。
    """
    def _reject() -> None:
        raise ConfigValueInvalid(f"{key} 取值非法：应为{spec.hint}", invalid_keys=(key,))

    if spec.kind == "bool":
        value = _to_bool(raw)
        if value is None:
            _reject()
        return value

    if spec.kind in {"int", "float"}:
        number = _to_number(raw, spec)
        if number is None:
            _reject()
        if spec.min_value is not None:
            if spec.exclusive_min and number <= spec.min_value:
                _reject()
            if not spec.exclusive_min and number < spec.min_value:
                _reject()
        if spec.max_value is not None and number > spec.max_value:
            _reject()
        return number

    if not isinstance(raw, str):
        _reject()
    text = raw.strip()
    if not text and not spec.allow_empty:
        _reject()
    if len(text) > spec.max_length:
        _reject()
    if spec.kind == "url" and not text.startswith(("http://", "https://")):
        _reject()
    return text


def validate_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """校验一组键值，返回规范化后的原生类型结果。

    白名单外的键、任一非法取值都会整体拒绝（不做部分应用）：线上模型配置宁可整批不生效，
    也不要留下「一半新一半旧」的状态。
    """
    unknown = sorted(set(values) - set(ALLOWED_KEYS))
    if unknown:
        raise ConfigKeyNotAllowed(
            f"不允许运行时修改的配置键: {', '.join(unknown)}",
            invalid_keys=unknown,
        )

    validated: dict[str, Any] = {}
    problems: list[str] = []
    invalid_keys: list[str] = []
    for key, raw in values.items():
        try:
            validated[key] = _coerce(key, _KEY_SPECS[key], raw)
        except ConfigValueInvalid as exc:
            problems.append(str(exc))
            invalid_keys.extend(exc.invalid_keys)
    if problems:
        raise ConfigValueInvalid("；".join(problems), invalid_keys=invalid_keys)
    return validated


def _to_env_string(value: Any) -> str:
    """覆盖值 → 环境变量字符串（bool 必须写成 ``true`` / ``false``）。"""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _write_file(path: Path, values: Mapping[str, Any]) -> None:
    """原子写：同目录临时文件 → fsync → ``os.replace`` 顶替目标。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{OVERRIDE_FILENAME}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(values), handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def load_overrides() -> dict[str, Any]:
    """读取覆盖文件。

    文件缺失、JSON 损坏或个别键非法时**不**让服务起不来：记录 warning 并丢弃问题项，
    否则一次手工误编辑会让 AIPE 直接无法启动。写入路径（PUT）才是严格校验的地方。
    """
    path = overrides_path()
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("运行时配置覆盖文件无法解析，已忽略 file=%s error=%s", path, type(exc).__name__)
        return {}
    if not isinstance(payload, dict):
        logger.warning("运行时配置覆盖文件内容不是对象，已忽略 file=%s", path)
        return {}

    try:
        return validate_values(payload)
    except (ConfigKeyNotAllowed, ConfigValueInvalid) as exc:
        logger.warning(
            "运行时配置覆盖文件含非法项，已整体忽略 file=%s keys=%s",
            path,
            ",".join(exc.invalid_keys),
        )
        return {}


def apply_overrides(values: Mapping[str, Any]) -> None:
    """把覆盖值写进 ``os.environ``，然后清掉 settings 与服务单例缓存。

    这是覆盖值真正生效的唯一入口。清缓存必须在写入之后：先清再写会按旧值重建一遍。
    被遮住的真实环境变量记进 ``_shadowed_env``，供摘除时还原；只写不删 —— 摘除多余键
    由 ``_activate`` 负责。
    """
    with _lock:
        for key, value in values.items():
            if key not in _shadowed_env and key in os.environ:
                _shadowed_env[key] = os.environ[key]
            os.environ[key] = _to_env_string(value)
    reset_runtime_caches()


def _restore_environ(key: str) -> None:
    """摘掉某个覆盖键：有被遮住的真实环境变量就还原，否则直接删除。"""
    original = _shadowed_env.pop(key, None)
    if original is None:
        os.environ.pop(key, None)
    else:
        os.environ[key] = original


def _activate(previous: Mapping[str, Any], values: Mapping[str, Any]) -> None:
    """把内存覆盖集合同步到 ``os.environ``：先摘掉不再覆盖的键，再应用新值。"""
    with _lock:
        for key in set(previous) - set(values):
            _restore_environ(key)
    apply_overrides(values)


def set_overrides(values: Mapping[str, Any]) -> dict[str, Any]:
    """校验 → 与现有覆盖合并 → 原子落盘 → 热更新；返回合并后的覆盖集合。

    合并（而不是整体替换）是有意为之：运维只想调 ``LLM_TEMPERATURE`` 时，不该因为
    一次 PUT 就把之前的 ``LLM_MODEL`` 覆盖悄悄抹掉、回落到 ``.env`` 里的旧值。
    要整体清空用 ``clear_overrides()``（DELETE /config）。

    校验失败时异常直接抛出：不写盘、不改 ``os.environ``，旧配置继续生效。
    """
    validated = validate_values(values)
    with _lock:
        previous = dict(_overrides)
        merged = {**previous, **validated}
        # 先落盘再改内存：落盘失败时内存与 environ 保持原样，不会出现「重启就变回去」的假成功。
        _write_file(overrides_path(), merged)
        _overrides.clear()
        _overrides.update(merged)
    _activate(previous, merged)
    return merged


def clear_overrides() -> None:
    """删除覆盖文件并回到 ``.env`` / 代码默认值（DELETE /config 与测试用）。"""
    with _lock:
        previous = dict(_overrides)
        overrides_path().unlink(missing_ok=True)
        _overrides.clear()
    _activate(previous, {})


def load_and_apply_on_startup() -> dict[str, Any]:
    """lifespan 启动钩子：读盘 → 校验 → 应用，返回实际生效的覆盖集合。

    容器 ``restart`` 不会重读 ``env_file``，也没有别的地方会恢复覆盖值，所以这里是
    「重启后覆盖仍然生效」的唯一保障。
    """
    values = load_overrides()
    with _lock:
        _overrides.clear()
        _overrides.update(values)
    # 进程刚起，environ 里不会有上次运行留下的覆盖键，previous 传空集即可。
    _activate({}, values)
    return dict(values)


def _env_provided_fields() -> frozenset[str]:
    """哪些 Settings 字段来自环境变量 / ``.env``，而不是代码默认值。

    探测前把覆盖值从 ``os.environ`` 里临时摘掉：被覆盖遮住的真实环境变量（记录在
    ``_shadowed_env``）要放回真身，覆盖新增的键直接删除；**没有被覆盖的键一律不碰**，
    否则容器 env_file 注入的值会被误判成「代码默认值」。
    用 ``model_fields_set`` 判断：pydantic-settings 会把 env / dotenv 提供的字段记进去。
    调用方是 async 路由且本函数里没有 await 点，摘除与还原之间不会有别的请求插进来。
    """
    restored = {key: os.environ.get(key) for key in _overrides}
    for key, original in _shadowed_env.items():
        os.environ[key] = original
    for key in _overrides:
        if key not in _shadowed_env:
            os.environ.pop(key, None)
    try:
        return frozenset(Settings().model_fields_set)
    finally:
        for key, value in restored.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _mask(key: str, value: Any) -> Any:
    """密钥只露后 4 位；空值原样返回（运维需要区分「没配」和「配了空串」）。"""
    if key not in SECRET_KEYS or not isinstance(value, str) or not value:
        return value
    if len(value) <= 4:
        return "*" * len(value)
    return f"****{value[-4:]}"


def config_snapshot() -> dict[str, Any]:
    """当前有效配置 + 每项来源（GET /config 用），密钥已脱敏。"""
    settings = get_settings()
    env_fields = _env_provided_fields()
    values: dict[str, Any] = {}
    provenance: dict[str, Provenance] = {}
    for key in ALLOWED_KEYS:
        field = _field_name(key)
        if key in _overrides:
            provenance[key] = "override"
        elif field in env_fields:
            provenance[key] = "env"
        else:
            provenance[key] = "default"
        values[key] = _mask(key, getattr(settings, field))
    return {
        "values": values,
        "provenance": provenance,
        "overridden_keys": sorted(_overrides),
        "overrides_file": str(overrides_path(settings)),
        # 只回报「写接口是否可用」，不回显 token 本身；GET 无需鉴权，这个信息不敏感。
        "write_enabled": bool(settings.config_admin_token),
    }


__all__ = [
    "ALLOWED_KEYS",
    "SECRET_KEYS",
    "OVERRIDE_FILENAME",
    "RuntimeConfigError",
    "ConfigKeyNotAllowed",
    "ConfigValueInvalid",
    "apply_overrides",
    "clear_overrides",
    "config_snapshot",
    "load_and_apply_on_startup",
    "load_overrides",
    "overrides_path",
    "set_overrides",
    "validate_values",
]
