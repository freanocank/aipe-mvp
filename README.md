# aipe-mvp

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-framework-009688.svg)](https://fastapi.tiangolo.com/)

English | [中文](README_ZH.md)

Translate game text through a FastAPI service. For each request, the service looks up project terminology, retrieves similar translations from Qdrant and applies the project’s style guide. The Chinese-to-English workflow for *Where Winds Meet* is one example.

## Start the API

You need Docker with Compose and access to a language model and an embedding service. From the repository root, create the local configuration once.

```sh
cd aipe
mkdir -p data
cp -n .env.example .env
```

Start with an empty `data/` directory. The Dockerfile copies its contents into the image at build time. Compose mounts the same directory at runtime, so you can add project files after the build. Keep confidential files out of subsequent builds too.

Set `LLM_API_KEY`, `LLM_BASE_URL`, `EMBEDDING_API_KEY` and `EMBEDDING_BASE_URL` in `.env`. Compose starts Qdrant and points the API at it. Keep credentials and client files out of Git.

```sh
docker compose up -d
curl -fsS http://localhost:8000/api/v1/health
```

Look for `"status":"ok"`, then open [the interactive API docs](http://localhost:8000/docs). The health check confirms that the API responds. It does not test the model or check whether the collection contains translations.

## Prepare a project

[Create a project profile and verify the stack](aipe/docs/OPERATIONS.md). Supply your own approved corpus, terminology and style guide. No client data or vector snapshots ship with the code. See the [setup and optional snapshot guide](aipe/QUICKSTART.md) and [API examples](aipe/API.md), both in Chinese. Check the configured model and search providers before sending project text.

## Repository layout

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
