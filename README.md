# aipe-mvp

This repository owns the AIPE translation engine. Integration pins a wheel built here and can run without a separate AIPE checkout. See the [internal release workflow](aipe/docs/ENGINE_RELEASE.md).

> Internal development version. See the [integration notice](INTEGRATION-NOTICE.md) and [upgrade notes](aipe/docs/AIPE_1_2.md) before use.

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-framework-009688.svg)](https://fastapi.tiangolo.com/)

English | [中文](README_ZH.md)

## Overview

Multi-project, multilingual game-localization translation service built with FastAPI, Qdrant, terminology, style guides, and RAG retrieval. Where Winds Meet ZH-to-EN is one supported use case.

## Key Capabilities

- Supports project-specific characters, relationships, scenes, multilingual terminology and protected tokens.
- Uses vector retrieval for translation memory and reference corpora.
- Combines terminology, style guides, and web-search fallback.

## Usage

Follow the [quickstart](aipe/QUICKSTART.md) and check `/api/v1/health` on the configured port. A healthy response confirms that the API is reachable. [Verify the project profile and its data](aipe/docs/OPERATIONS.md) before translating. See the [API examples](aipe/API.md).

## Backend services

Shared corpora, asynchronous ingestion, knowledge documents, terminology extraction, streaming chat and runtime configuration are exposed through FastAPI. See `/docs` for the live schema.

## Command and Configuration Reference

```
aipe/
├── app/
│   ├── api/          # FastAPI routes: translate / rag / terminology / style_guide
│   ├── services/     # translation pipeline, LLM, RAG, terminology, style guides, web search, vision
│   ├── schemas/      # Pydantic models
│   ├── utils/        # file parsing, clustering, progress tracking, text processing
│   ├── config.py     # pydantic-settings config (all via environment variables)
│   └── main.py
├── scripts/          # corpus ingestion and batch translation
├── tests/            # pytest
├── Dockerfile
└── docker-compose.yml
scripts/              # corpus cleaning / Qdrant ingestion / file checks
```

```bash
test -f aipe/.env || cp aipe/.env.example aipe/.env   # add LLM / embedding API key and Qdrant URL
cd aipe
docker compose up -d --build
```
