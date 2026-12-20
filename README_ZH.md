# aipe-mvp

本仓库统一维护 AIPE 翻译引擎。集成工具通过版本号和 SHA-256 锁定本仓库构建的安装包，无需另行下载源码。参见[内部发布流程](aipe/docs/ENGINE_RELEASE.md)。

> 本地内部开发版。根目录许可适用于 AIPE 原有代码，集成工具的受限改动另有使用范围。请先阅读[使用范围](INTEGRATION-NOTICE.md)和[升级说明](aipe/docs/AIPE_1_2.md)。

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-framework-009688.svg)](https://fastapi.tiangolo.com/)

[English](README.md) | 中文

面向多项目、多语言对的游戏本地化 AI 翻译服务。FastAPI + Qdrant 向量检索 + LLM，带术语库、风格指南、RAG 召回和 Web 搜索兜底；燕云十六声中译英是当前支持的应用场景之一。

## 能力

- 项目档案与语境：多目标语言、人物关系、场景规则、单语参考库及逐行 Tag 约束
- 资源管理：共享语料库、异步入库、知识库、多表术语候选、术语提取与候选翻译
- 服务接口：流式助手、运行时模型配置及请求追踪

- 翻译流水线：术语注入 → RAG 召回相似译例 → 风格指南约束 → LLM 生成
- 术语管理：精确/模糊匹配查询、批量导入
- 向量检索：Qdrant dense + sparse BM25 + RRF 混合召回
- 风格指南：检索匹配、按场景注入
- Web 搜索兜底：RAG 弱召回或术语未命中时调博查搜索补充上下文
- 视觉分析：从配图提取对汉译英有帮助的信息
- 批量处理：异步并发 + 断点续传

## 结构

```
aipe/
├── app/
│   ├── api/          # FastAPI 路由：translate / rag / terminology / style_guide
│   ├── services/     # 翻译流水线、LLM、RAG、术语、风格、Web 搜索、视觉
│   ├── schemas/      # Pydantic 模型
│   ├── utils/        # 文件解析、聚类、进度、文本处理
│   ├── config.py     # pydantic-settings 配置（全部走环境变量）
│   └── main.py
├── scripts/          # 语料入库、批量翻译
├── tests/            # pytest
├── Dockerfile
└── docker-compose.yml
scripts/              # 语料清洗 / Qdrant 入库 / 文件检查
```

## 运行

需 Docker + Docker Compose。

```bash
cd aipe
mkdir -p data
test -f .env || cp .env.example .env   # 启动前填写获准使用的模型服务地址和密钥
docker compose up -d --build
docker compose ps
curl -fsS http://localhost:8000/api/v1/health
```

按[快速入门](aipe/QUICKSTART.md)检查 `/api/v1/health`，再打开[交互式文档](http://localhost:8000/docs)。如果设置了 `AIPE_PORT`，请替换端口。健康检查只说明 API 可以响应。请先[创建项目配置](aipe/docs/OPERATIONS.md#add-a-project-profile)，导入获授权的语料、术语和风格指南，再试译并检查检索效果。请求格式见[接口说明](aipe/API.md)。

## 数据与密钥

仓库**只含代码**。以下不在仓库内，需自备：

- 语料、术语库、风格指南、向量快照（`*.snapshot` / `corpus/` / `aipe/data/`）—— 体积大且属客户机密
- `.env` 里的 LLM / Embedding / 博查 API key —— 照 `aipe/.env.example` 自行填写
