# Quick Start

## 前置要求

- Docker + Docker Compose

---

## 1. 进入仓库的 aipe 目录

升级旧环境前先阅读[升级说明](docs/AIPE_1_2.md)。新环境可直接使用空的 Qdrant。

```bash
cd aipe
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

验证：
```bash
curl http://localhost:8000/api/v1/health
```

返回结果含 `"status": "ok"` 即启动成功，API 文档见 http://localhost:8000/docs
