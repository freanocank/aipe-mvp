# 启动翻译服务

## 前置要求

- Docker + Docker Compose

---

## 1. 进入仓库的 aipe 目录

升级旧环境前先阅读[升级说明](docs/AIPE_1_2.md)。新环境可直接使用空的 Qdrant。

```bash
cd aipe
mkdir -p data
```

## 2. 配置环境变量（如果缺少的话）

```bash
test -f .env || cp .env.example .env
```

编辑 `.env`，填入以下必填项：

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
```

在 `.env` 中自定义了 `AIPE_PORT` 时，请将下方的 8000 换成对应端口。

```bash
curl http://localhost:8000/api/v1/health
```

返回 `"status":"ok"` 说明服务可以响应。打开[交互式文档](http://localhost:8000/docs)，按[项目配置与验证](docs/OPERATIONS.md)核对语料、术语和风格指南，再用一条允许发送给模型的文本试译。
