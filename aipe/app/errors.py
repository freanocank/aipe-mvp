"""共享业务异常。

放在独立模块避免 ``app.main`` ↔ ``app.services`` 的循环导入。
"""


class TranslationError(Exception):
    """翻译流程业务异常（LLM 调用失败、术语校验失败等）。"""


class EmbeddingUnavailableError(TranslationError):
    """Embedding 上游无法建立连接。

    ``endpoint`` 仅保存 scheme/host，避免把 API Key 等配置内容写入响应或日志。
    """

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        super().__init__(f"无法连接 Embedding 服务: {endpoint}")


class TerminologyError(Exception):
    """术语表加载 / 解析失败。"""


class StyleGuideError(Exception):
    """风格指南加载 / 解析失败。"""
