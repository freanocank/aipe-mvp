# aipe-mvp

This repository owns the AIPE translation engine. Integration pins a wheel built here and can run without a separate AIPE checkout. See the [internal release workflow](aipe/docs/ENGINE_RELEASE.md).

> Internal development version. The root license applies to the original AIPE files. Internal integration changes are restricted. See the [integration notice](INTEGRATION-NOTICE.md) and [upgrade notes](aipe/docs/AIPE_1_2.md) before use.

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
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

Follow the [quickstart and optional snapshot guide](aipe/QUICKSTART.md). Use Docker Compose with approved translation and embedding services. Set `LLM_API_KEY`, `LLM_BASE_URL`, `EMBEDDING_API_KEY` and `EMBEDDING_BASE_URL` in `aipe/.env` before starting the stack. Compose connects the API to Qdrant and mounts `aipe/data/` at runtime. Keep credentials and project data out of Git.

Check `/api/v1/health` on the configured port (default 8000). A healthy response confirms that the API is reachable. Open the [interactive API docs](http://localhost:8000/docs), [create a project profile](aipe/docs/OPERATIONS.md#add-a-project-profile) and verify retrieval with approved sample text. Supply your own corpus, terminology and style guide. Check your model and search providers before translating. See the [API examples](aipe/API.md).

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
cd aipe
mkdir -p data
test -f .env || cp .env.example .env   # edit .env before starting Compose
docker compose up -d --build
docker compose ps
curl -fsS http://localhost:8000/api/v1/health
```
