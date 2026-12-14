# AIPE 引擎发布

AIPE 仓库的 `aipe/app/` 是翻译引擎的唯一源码。翻译流水线、模型调用、提示词、检索、上下文、术语提取和推理接口统一在这里修改。独立服务直接运行同一份源码。工作台消费由它构建的 Python wheel，保留自己的部署配置、项目规则、业务 API、前端与 LQE。

本次引擎版本为 **1.3.0**，HTTP 契约为 **1.2.0**。`GET /api/v1/health` 的 `engine_version` 标识安装包，`version` 标识接口。工作台严格校验 `GET /api/v1/capabilities` 的 `api_version`。普通修复只递增引擎版本。改变接口契约前先准备消费端的兼容测试。

## 生成内部版本包

1. 在独立、干净的检出目录中工作。更新 `pyproject.toml` 的项目版本及 `app/__init__.py` 的 `__version__`。使用 Python 3.12 与 uv 0.11.17，运行 `uv lock` 并审查依赖变动。
2. 在 `aipe/` 目录验证和打包。测试使用合成数据，不在挂有客户资源或模型密钥的目录中测试。

   ```bash
   uv sync --locked
   uv run --locked python scripts/run_checks.py --local
   uv run --locked python scripts/build_runtime.py
   ```

3. 构建脚本从临时目录调用 uv 内置构建器，只打包 `app/` 的 Python 模块、通用术语配置、来源清单与许可声明。不会打包项目档案、私有规则、测试、向量数据或本机配置。输出位于 `dist/`，命令同时打印 SHA-256。相同版本不能替换为不同字节。
4. 在源码仓库保留对应版本记录。向工作台维护者提供经核对的 wheel 和摘要。工作台在自己的仓库执行 `backend/aipe/scripts/engine.py pin`，运行契约测试，再更新镜像。已交付的安装不会随开发分支自动变化。

仅限内部交付，详见 [NOTICE](../NOTICE.md)。不要把 wheel 上传到公共包索引。

## 部署专用规则

`game_zh` 是内置通用配置。部署方可通过 `TERM_PROFILES_DIR` 指向只读 YAML 目录，文件名去掉扩展名后作为术语提取的 `profile` 参数。允许小写英文字母开头，后接小写字母、数字、下划线或短横线，全长不超过 64 个字符。未知名称和路径会被拒绝。修改规则后重启引擎。项目规则由部署方单独管理。
