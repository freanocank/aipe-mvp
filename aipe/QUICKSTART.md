# 启动翻译服务

## 前置要求

- Docker 和 Docker Compose
- 项目允许使用的翻译模型和向量模型服务
- 首次构建需能获取锁定的 Python 依赖，包括 GitHub 上的 [jieba 兼容补丁](https://github.com/fxsjy/jieba/pull/820)。该补丁尚未合入上游发布版，仓库固定了提交和 SHA-256。离线环境需预先准备对应归档或已构建的镜像。

---

## 1. 进入仓库的 aipe 目录

升级旧环境前先阅读[升级说明](docs/AIPE_1_2.md)。新环境可直接使用空的 Qdrant。

```bash
cd aipe
mkdir -p data
```

Compose 运行时将 `./data` 挂载到 `/app/data`，镜像构建时不复制项目数据。请将客户文件和密钥留在 Git 之外。

## 2. 配置环境变量

```bash
test -f .env || cp .env.example .env
```

保留已有的 `.env`，核对模型名称、向量维度和服务地址，并填写以下必填项。

```
LLM_API_KEY=...
LLM_BASE_URL=...
EMBEDDING_API_KEY=...
EMBEDDING_BASE_URL=...
```

---

## 3. 启动全部服务

```bash
docker compose up -d --build
docker compose ps
```

在 `.env` 中自定义了 `AIPE_PORT` 时，请将下方的 8000 换成对应端口。

```bash
curl -fsS http://localhost:8000/api/v1/health
```

如果服务刚启动还连不上，运行 `docker compose logs --tail=50 api` 查看启动日志。返回 `"status":"ok"` 只说明 API 可以响应。请先[创建项目配置](docs/OPERATIONS.md#add-a-project-profile)。打开[交互式文档](http://localhost:8000/docs)，按[项目配置与验证](docs/OPERATIONS.md)核对语料、术语和风格指南，再用一条允许发送给模型的文本试译。

## 4. 从已有快照恢复译例（可选）

仓库不附带客户快照。只有在你持有获授权的 Qdrant 快照、确认版本兼容且目标集合为空时，才需要下面这一步。已有数据先备份，避免覆盖。

如果在 `.env` 中设置了 `AIPE_QDRANT_HOST_PORT`，请把下面的 6333 换成实际端口。把快照放在当前 `aipe/` 目录，示例文件名为 `yanyun_0512.snapshot`。把两条命令中的 `yanyun_corpus` 换成 `.env` 里的 `QDRANT_COLLECTION`。这里使用 [Qdrant 的文件上传恢复接口](https://api.qdrant.tech/api-reference/snapshots/recover-from-uploaded-snapshot)。

```sh
curl -fsS -F 'snapshot=@yanyun_0512.snapshot' 'http://localhost:6333/collections/yanyun_corpus/snapshots/upload?priority=snapshot'
curl -fsS http://localhost:6333/collections/yanyun_corpus
```

检查集合状态和数据量，再试一次检索。迁移到另一台机器时，还要单独恢复 `data/` 下的文件和进度记录，并在新环境配置密钥。
