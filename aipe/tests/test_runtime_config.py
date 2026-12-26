"""运行时配置接口（缺口分析方案 B）与视觉配置自洽（缺口 5.7）。

覆盖的关键约定：

- 白名单外的键、非法取值一律整批拒绝，且不留副作用（不写盘、不改 ``os.environ``）；
- PUT 之后 ``get_settings()`` 与**已构造过的服务实例**都必须换成新值 —— 只清 settings
  缓存会出现「接口说改了、链路还在用旧模型」，所以这里直接断言服务实例也被重建；
- 写接口 fail closed：未配置 ``CONFIG_ADMIN_TOKEN`` 时 503，缺 token / token 不匹配 401；
- ``GET`` 不需要 token，但密钥只露后 4 位；
- 覆盖值落盘后，重启（lifespan 启动钩子）必须能读回。
"""

from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.dependencies import get_llm_service, get_vision_service, reset_runtime_caches
from app.main import app
from app.services import runtime_config
from app.services.vision_service import VisionService

ADMIN_TOKEN = "test-admin-token"
OVERRIDE_FILE = "runtime_config.json"


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path, monkeypatch):
    """每个测试独立：data_dir 指向 tmp_path、token 固定、白名单键从环境里清干净。

    autouse 是必要的：任何测试都不该被开发机 shell 里导出的 LLM_* 影响，
    也不该把覆盖状态（内存 + 落盘）泄漏给下一个测试。
    """
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    # Keep the whitelist checks independent of the real integration test endpoint.
    monkeypatch.setenv("QDRANT_HOST", "localhost")
    monkeypatch.setenv("CONFIG_ADMIN_TOKEN", ADMIN_TOKEN)
    for key in runtime_config.ALLOWED_KEYS:
        monkeypatch.delenv(key, raising=False)
    reset_runtime_caches()
    runtime_config.clear_overrides()
    yield tmp_path
    runtime_config.clear_overrides()
    reset_runtime_caches()


def _put(client: TestClient, values: dict, token: str | None = ADMIN_TOKEN):
    headers = {"X-Admin-Token": token} if token is not None else {}
    return client.put("/api/v1/config", json={"values": values}, headers=headers)


def _remove(client: TestClient, token: str | None = ADMIN_TOKEN):
    headers = {"X-Admin-Token": token} if token is not None else {}
    return client.delete("/api/v1/config", headers=headers)


# ---------- GET：只读、脱敏 ----------


def test_get_config_is_open_but_masks_secrets(isolated_runtime, monkeypatch):
    secret = "sk-abcdefghijklmnop1234"
    monkeypatch.setenv("LLM_API_KEY", secret)
    monkeypatch.setenv("BOCHA_API_KEY", "abc")
    reset_runtime_caches()

    with TestClient(app) as client:
        response = client.get("/api/v1/config")

    assert response.status_code == 200
    body = response.json()
    assert body["values"]["LLM_API_KEY"] == "****1234"
    assert body["values"]["BOCHA_API_KEY"] == "***"  # 短于 4 位时全遮
    assert secret not in response.text
    assert body["provenance"]["LLM_API_KEY"] == "env"
    assert body["provenance"]["LLM_MODEL"] == "default"
    assert body["write_enabled"] is True


# ---------- 写操作 fail closed ----------


def test_write_is_disabled_when_admin_token_is_not_configured(isolated_runtime, monkeypatch):
    monkeypatch.delenv("CONFIG_ADMIN_TOKEN", raising=False)
    reset_runtime_caches()

    with TestClient(app) as client:
        put = _put(client, {"LLM_MODEL": "deepseek-chat"})
        delete = _remove(client)

    for response in (put, delete):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "config_write_disabled"
        # 报错信息要告诉运维怎么开启，否则线上只能猜。
        assert "CONFIG_ADMIN_TOKEN" in response.json()["error"]["message"]
    # 未配置 token 时「带了 token」也不放行，且不留任何副作用。
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert get_settings().llm_model == "gpt-4o"


def test_write_requires_a_matching_admin_token(isolated_runtime):
    with TestClient(app) as client:
        missing = _put(client, {"LLM_MODEL": "deepseek-chat"}, token=None)
        wrong = _put(client, {"LLM_MODEL": "deepseek-chat"}, token="not-the-token")
        delete = _remove(client, token=None)

    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "config_admin_token_required"
    assert wrong.status_code == 401
    assert wrong.json()["error"]["code"] == "config_admin_token_invalid"
    assert delete.status_code == 401
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert get_settings().llm_model == "gpt-4o"


# ---------- 校验：白名单与取值 ----------


def test_put_rejects_keys_outside_the_whitelist(isolated_runtime):
    qdrant_host_before = os.environ.get("QDRANT_HOST")

    with TestClient(app) as client:
        response = _put(client, {"QDRANT_HOST": "evil.example", "LLM_MODEL": "deepseek-chat"})

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "config_key_not_allowed"
    assert "QDRANT_HOST" in body["error"]["message"]
    # 整批拒绝：白名单内的 LLM_MODEL 也不能被顺手写进去。
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert os.environ.get("QDRANT_HOST") == qdrant_host_before
    assert get_settings().qdrant_host == "localhost"
    assert get_settings().llm_model == "gpt-4o"


@pytest.mark.parametrize(
    ("values", "expected_key"),
    [
        ({"LLM_TEMPERATURE": 3.5}, "LLM_TEMPERATURE"),
        ({"LLM_TEMPERATURE": -0.1}, "LLM_TEMPERATURE"),
        ({"LLM_TIMEOUT": 0}, "LLM_TIMEOUT"),
        ({"LLM_TIMEOUT": -5}, "LLM_TIMEOUT"),
        ({"LLM_TIMEOUT": "sixty"}, "LLM_TIMEOUT"),
        ({"LLM_MAX_RETRIES": "many"}, "LLM_MAX_RETRIES"),
        ({"LLM_MAX_RETRIES": 2.5}, "LLM_MAX_RETRIES"),
        ({"LLM_BASE_URL": "api.deepseek.com/v1"}, "LLM_BASE_URL"),
        ({"LLM_MODEL": "   "}, "LLM_MODEL"),
        ({"WEB_SEARCH_ENABLED": "maybe"}, "WEB_SEARCH_ENABLED"),
        ({"EMBEDDING_DIMENSIONS": 0}, "EMBEDDING_DIMENSIONS"),
    ],
)
def test_put_rejects_invalid_values_without_writing(isolated_runtime, values, expected_key):
    with TestClient(app) as client:
        response = _put(client, values)

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "config_value_invalid"
    assert expected_key in body["error"]["message"]
    # 关键：非法取值既不写盘，也不污染 os.environ 与内存状态。
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert os.environ.get("LLM_TEMPERATURE") is None
    assert get_settings().llm_temperature == 0.3
    assert get_settings().llm_timeout == 60.0
    assert get_settings().llm_model == "gpt-4o"


# ---------- 热更新：缓存必须真的被清 ----------


def test_put_hot_updates_settings_and_cached_services(isolated_runtime):
    # 先预热缓存：模拟「进程已经用旧模型服务过请求」。
    cached_settings = get_settings()
    cached_llm = get_llm_service()
    assert cached_settings.llm_model == "gpt-4o"
    assert cached_llm.model == "gpt-4o"

    with TestClient(app) as client:
        response = _put(
            client,
            {
                "LLM_MODEL": "deepseek-chat",
                "LLM_TEMPERATURE": 0.7,
                "WEB_SEARCH_ENABLED": True,
            },
        )
        assert response.status_code == 200

        # 核心断言：settings 与服务构造器缓存都被清了，链路立刻换新模型。
        # 只清 get_settings() 的话，下面这两条会失败（接口说改了、实际还在用旧模型）。
        assert get_settings() is not cached_settings
        assert get_settings().llm_model == "deepseek-chat"
        assert get_settings().llm_temperature == 0.7
        assert get_settings().web_search_enabled is True
        assert get_llm_service() is not cached_llm
        assert get_llm_service().model == "deepseek-chat"

        # 热更新刻意不 aclose 旧实例：在飞请求手里的旧服务仍然可用。
        assert not cached_llm._chat_client.is_closed()

    body = response.json()
    assert body["values"]["LLM_MODEL"] == "deepseek-chat"
    assert body["provenance"]["LLM_MODEL"] == "override"
    assert body["provenance"]["WEB_SEARCH_ENABLED"] == "override"
    assert body["provenance"]["LLM_TEMPERATURE"] == "override"
    assert body["overridden_keys"] == ["LLM_MODEL", "LLM_TEMPERATURE", "WEB_SEARCH_ENABLED"]
    assert os.environ["LLM_MODEL"] == "deepseek-chat"
    assert os.environ["WEB_SEARCH_ENABLED"] == "true"

    # 落盘用原生 JSON 类型，重启后能原样读回。
    persisted = json.loads((isolated_runtime / OVERRIDE_FILE).read_text(encoding="utf-8"))
    assert persisted == {
        "LLM_MODEL": "deepseek-chat",
        "LLM_TEMPERATURE": 0.7,
        "WEB_SEARCH_ENABLED": True,
    }


def test_put_merges_with_existing_overrides(isolated_runtime):
    """PUT 是增量合并：运维只调温度时不该把模型覆盖抹掉、悄悄回落到 .env。"""

    with TestClient(app) as client:
        _put(client, {"LLM_MODEL": "deepseek-chat"})
        second = _put(client, {"LLM_TEMPERATURE": 0.9})

    assert second.status_code == 200
    assert second.json()["overridden_keys"] == ["LLM_MODEL", "LLM_TEMPERATURE"]
    assert get_settings().llm_model == "deepseek-chat"
    assert get_settings().llm_temperature == 0.9


def test_put_empty_vision_model_falls_back_to_llm_model(isolated_runtime):
    with TestClient(app) as client:
        response = _put(client, {"LLM_MODEL": "deepseek-chat", "VISION_MODEL": ""})

    assert response.status_code == 200
    assert get_settings().vision_model == ""
    assert get_vision_service().model == "deepseek-chat"


# ---------- DELETE：回到 .env / 环境变量 / 默认值 ----------


def test_delete_restores_env_and_default_values(isolated_runtime, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "bge-m3")  # 模拟 env_file / docker env 注入的值
    reset_runtime_caches()

    with TestClient(app) as client:
        _put(client, {"LLM_MODEL": "claude-sonnet-5", "EMBEDDING_MODEL": "text-embedding-3-large"})
        assert get_settings().embedding_model == "text-embedding-3-large"
        assert get_llm_service().embedding_model == "text-embedding-3-large"

        response = _remove(client)

    assert response.status_code == 200
    body = response.json()
    assert body["overridden_keys"] == []
    assert body["values"]["LLM_MODEL"] == "gpt-4o"  # 回到代码默认值
    assert body["values"]["EMBEDDING_MODEL"] == "bge-m3"  # 回到环境变量，而不是默认值
    assert body["provenance"]["LLM_MODEL"] == "default"
    assert body["provenance"]["EMBEDDING_MODEL"] == "env"
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert "LLM_MODEL" not in os.environ
    # 被覆盖遮住的真实环境变量必须还原，否则 DELETE 会把它一起删掉。
    assert os.environ["EMBEDDING_MODEL"] == "bge-m3"
    assert get_settings().embedding_model == "bge-m3"


# ---------- 启动恢复 ----------


def test_startup_restores_persisted_overrides(isolated_runtime):
    (isolated_runtime / OVERRIDE_FILE).write_text(
        json.dumps({"LLM_MODEL": "claude-sonnet-5", "WEB_SEARCH_ENABLED": True}),
        encoding="utf-8",
    )

    # restart 不会重读 env_file，覆盖值只在 lifespan 启动钩子里恢复。
    with TestClient(app) as client:
        assert get_settings().llm_model == "claude-sonnet-5"
        assert get_settings().web_search_enabled is True
        assert get_llm_service().model == "claude-sonnet-5"
        body = client.get("/api/v1/config").json()

    assert body["provenance"]["LLM_MODEL"] == "override"
    assert body["values"]["LLM_MODEL"] == "claude-sonnet-5"
    assert body["overridden_keys"] == ["LLM_MODEL", "WEB_SEARCH_ENABLED"]


def test_startup_ignores_a_corrupt_override_file(isolated_runtime):
    """手工改坏文件不能把 AIPE 弄成起不来，退回 .env / 默认值即可。"""

    (isolated_runtime / OVERRIDE_FILE).write_text("{ not json", encoding="utf-8")

    with TestClient(app):
        assert get_settings().llm_model == "gpt-4o"


def test_startup_drops_the_whole_file_when_one_key_is_invalid(isolated_runtime):
    (isolated_runtime / OVERRIDE_FILE).write_text(
        json.dumps({"QDRANT_HOST": "evil.example", "LLM_MODEL": "claude-sonnet-5"}),
        encoding="utf-8",
    )

    with TestClient(app):
        # 含非法项时整份覆盖作废（含其中合法的 LLM_MODEL），不留「半套配置」。
        assert get_settings().llm_model == "gpt-4o"
        assert get_settings().qdrant_host == "localhost"


# ---------- 视觉配置自洽（缺口 5.7） ----------


class FakeCompletions:
    """记录调用参数并返回固定内容的假 chat.completions。"""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)

        class _Message:
            content = "识别结果"

        class _Choice:
            message = _Message()

        class _Response:
            choices = (_Choice(),)
            usage = None

        return _Response()


class FakeClient:
    def __init__(self) -> None:
        self.completions = FakeCompletions()
        self.chat = self


def test_vision_model_default_must_not_name_a_concrete_model():
    """默认值只能是空串：写死任何模型名都会打到不提供该模型的网关上（缺口 5.7）。"""

    assert Settings.model_fields["vision_model"].default == ""


@pytest.mark.asyncio
async def test_vision_request_uses_the_same_model_as_the_llm_gateway():
    """base_url / api_key 复用 llm_*，模型就必须同源，否则请求必然失败。"""

    settings = Settings(
        _env_file=None,
        llm_model="deepseek-chat",
        llm_base_url="https://api.deepseek.com/v1",
        llm_api_key="test-key",
    )
    service = VisionService(settings)
    client = FakeClient()
    service._client = client  # type: ignore[assignment]

    await service.analyze_image_bytes(b"png")

    assert client.completions.calls[0]["model"] == "deepseek-chat"
    # 同一个 settings 同时决定模型与网关：网关是 DeepSeek，模型就不能是 qwen3.6-plus。
    real_client = VisionService(settings)._client
    assert str(real_client.base_url).rstrip("/") == settings.llm_base_url


@pytest.mark.asyncio
async def test_explicit_vision_model_still_wins():
    """显式设置 VISION_MODEL 时以显式值为准（例如同网关上的多模态模型）。"""

    settings = Settings(
        _env_file=None,
        llm_model="deepseek-chat",
        vision_model="qwen-vl-max",
        llm_api_key="test-key",
    )
    service = VisionService(settings)
    client = FakeClient()
    service._client = client  # type: ignore[assignment]

    await service.analyze_image_bytes(b"png")

    assert client.completions.calls[0]["model"] == "qwen-vl-max"


def test_clearing_multiple_updates_restores_absent_values_too(isolated_runtime, monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "env-embedding")
    with TestClient(app) as client:
        assert _put(client, {"LLM_MODEL": "first", "EMBEDDING_MODEL": "first-embedding"}).is_success
        assert _put(client, {"WEB_SEARCH_ENABLED": True}).is_success
        assert _put(client, {"LLM_MODEL": "last", "EMBEDDING_MODEL": "last-embedding"}).is_success
        body = _remove(client).json()
        assert "LLM_MODEL" not in os.environ
        assert "WEB_SEARCH_ENABLED" not in os.environ
        assert body["provenance"]["LLM_MODEL"] == "default"
        assert body["values"]["LLM_MODEL"] == "gpt-4o"
        assert body["values"]["EMBEDDING_MODEL"] == "env-embedding"


@pytest.mark.parametrize("content", [None, "{", '{"LLM_MODEL":"a","LLM_MODEL":"b"}', '{"LLM_TIMEOUT":24}'])
def test_reloading_overrides_removes_no_longer_persisted_keys(isolated_runtime, content):
    runtime_config.set_overrides({"LLM_MODEL": "old"})
    path = isolated_runtime / OVERRIDE_FILE
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    runtime_config.load_and_apply_on_startup()
    assert "LLM_MODEL" not in os.environ
    assert get_settings().llm_model == "gpt-4o"
    assert runtime_config.config_snapshot()["provenance"]["LLM_MODEL"] == "default"


def test_config_snapshot_never_removes_live_overrides_to_compute_provenance(isolated_runtime, monkeypatch):
    runtime_config.set_overrides({"LLM_MODEL": "active"})
    actual = os.environ
    events = []

    class Observed(dict):
        def pop(self, name, default=None):
            events.append(name)
            return super().pop(name, default)

        def __setitem__(self, name, value):
            events.append(name)
            return super().__setitem__(name, value)

    with monkeypatch.context() as scoped:
        scoped.setattr(os, "environ", Observed(actual))
        response = runtime_config.config_snapshot()
    assert response["values"]["LLM_MODEL"] == "active"
    assert "LLM_MODEL" not in events


@pytest.mark.parametrize(("key", "value"), [
    ("LLM_TEMPERATURE", "nan"), ("LLM_TIMEOUT", float("nan")),
    ("LLM_MAX_RETRIES", "--1"), ("EMBEDDING_DIMENSIONS", "²"),
    ("EMBEDDING_DIMENSIONS", "8" * 5000), ("LLM_TIMEOUT", 10 ** 400),
    ("LLM_BASE_URL", "https://"), ("EMBEDDING_BASE_URL", "http://bad host/v1"),
    ("LLM_BASE_URL", "https://example.test:99999/v1"),
    ("LLM_BASE_URL", "https://example.test:invalid/v1"),
    ("LLM_MODEL", "bad\x00model"), ("LLM_API_KEY", "key\nbroken"),
], ids=["nan-string", "nan", "sign", "non-decimal", "huge-digits", "huge-float", "no-host", "space",
        "port-range", "port-type", "nul", "line-break"])
def test_invalid_runtime_values_never_reach_storage_or_environment(isolated_runtime, key, value):
    with pytest.raises(runtime_config.ConfigValueInvalid):
        runtime_config.validate_values({"LLM_MODEL": "keep", key: value})
    assert not (isolated_runtime / OVERRIDE_FILE).exists()
    assert "LLM_MODEL" not in os.environ


def test_config_duplicate_json_is_rejected_before_replacement(isolated_runtime):
    with TestClient(app) as client:
        response = client.put(
            "/api/v1/config", headers={"X-Admin-Token": ADMIN_TOKEN, "Content-Type": "application/json"},
            content='{"values":{"LLM_MODEL":"before","LLM_MODEL":"after"}}',
        )
        assert response.status_code == 422 and "before" not in response.text
        assert not (isolated_runtime / OVERRIDE_FILE).exists()
        assert get_settings().llm_model == "gpt-4o"
