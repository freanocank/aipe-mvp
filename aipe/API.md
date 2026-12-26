# AIPE 游戏本地化服务 — API 文档

**接口版本** 1.2.0，详见[引擎发布说明](docs/ENGINE_RELEASE.md)
**服务名称**: `yanyun-ai-translate`  
**交互式文档**: 启动后访问 [交互式文档](http://localhost:8000/docs)（默认端口）

---

请先按[快速入门](QUICKSTART.md)启动服务。以下示例使用《燕云十六声》中译英项目，实际使用的术语、风格指南和语料集合由[项目配置](docs/OPERATIONS.md#add-a-project-profile)决定。

## 目录

- [概述](#概述)
- [Base URL](#base-url)
- [通用约定](#通用约定)
- [错误处理](#错误处理)
- [Health — 健康检查](#health--健康检查)
  - [GET /capabilities — 能力契约](#get-capabilities--能力契约)
- [Translate — 翻译](#translate--翻译)
  - [POST /translate — 单句/批量翻译](#post-translate--单句批量翻译)
  - [POST /translate/file — 文件上传翻译](#post-translatefile--文件上传翻译)
  - [GET /translate/task/{task_id} — 查询任务状态](#get-translatetasktask_id--查询任务状态)
  - [GET /translate/task/{task_id}/csv — 导出 CSV](#get-translatetasktask_idcsv--导出-csv)
- [Terminology — 术语表](#terminology--术语表)
  - [POST /terminology/upload — 上传术语表](#post-terminologyupload--上传术语表)
  - [GET /terminology — 查询术语表](#get-terminology--查询术语表)
- [RAG — 双语语料库](#rag--双语语料库)
  - [POST /rag/corpus/upload — 上传语料](#post-ragcorpusupload--上传语料)
  - [POST /rag/search — 手动检索测试](#post-ragsearch--手动检索测试)
- [Web Search — 外部搜索](#web-search--外部搜索)
  - [POST /web-search — 手动外部搜索](#post-web-search--手动外部搜索)
- [Style Guide — 风格指南](#style-guide--风格指南)
  - [POST /style-guide/upload — 上传风格指南](#post-style-guideupload--上传风格指南)
  - [GET /style-guide — 查询风格指南](#get-style-guide--查询风格指南)
- [数据模型](#数据模型)
- [文件格式说明](#文件格式说明)
- [环境变量配置](#环境变量配置)

---

## 概述

服务支持多项目和多种语言方向。下文保留原有调用示例，完整接口见运行中的 `/docs` 和[升级说明](docs/AIPE_1_2.md)。

- **术语表（Terminology）**：确保角色名、地名、技能等专有名词译名一致
- **RAG（检索增强生成）**：从历史双语语料中检索相似句子作为 LLM 参考
- **风格指南（Style Guide）**：约束译文的语言风格（武侠 / 江湖 / 古风调性）
- **结构聚类（Cluster）**：将句式高度相似的句子合并为一次 LLM 调用，保证模板词一致性
- **对话模式（Dialog Mode）**：按对话 ID 聚合，整段对话一次 LLM 调用，保持上下文连贯
- **项目结构化上下文**：按 profile 中的人物别名、关系、场景和语境规则选择最小必要内容注入 Prompt

---

## Base URL

```
http://localhost:8000/api/v1
```

所有业务接口均以 `/api/v1` 为前缀。根路径 `GET /` 返回服务信息。

---

## 通用约定

| 项目 | 说明 |
|------|------|
| 协议 | HTTP/1.1 |
| 请求编码 | `application/json`（JSON 接口）或 `multipart/form-data`（文件上传接口）|
| 响应编码 | `application/json`，UTF-8 |
| 时间戳 | ISO 8601 字符串 |
| 布尔值 | JSON `true` / `false` |
| 空值 | JSON `null` |

---

## 错误处理

客户端应读取 `error.code` 和 `error.request_id`，保留 `detail` 用于诊断。例如参数校验失败时会返回 HTTP 422，以下省略字段级详情。

```json
{
  "error": {"code": "validation_failed", "message": "请求参数校验失败", "request_id": "req_example"},
  "detail": {"code": "validation_failed", "message": "请求参数校验失败", "request_id": "req_example"}
}
```

语言对与档案冲突或编辑版本过期会返回 409。模型调用异常时，检查顶层错误以及批次中每条结果的 `status` 和 `error_msg`。

---

## Health — 健康检查

### GET /health

检查服务是否正常运行。

**请求**：无参数

**响应** `200 OK`：

```json
{
  "status": "ok",
  "service": "yanyun-ai-translate",
  "version": "1.2.0",
  "engine_version": "1.3.0",
  "chat_mode": "demo",
  "capabilities_url": "/api/v1/capabilities"
}
```

**示例**：

```bash
curl http://localhost:8000/api/v1/health
```

### GET /capabilities — 能力契约

供集成方在启动时机器校验 AIPE 版本和稳定能力。`schema_version`
只表示本响应的 JSON 结构版本；各能力的 `version` 表示对应请求/响应
语义版本。集成方应校验所需能力及其版本，不应仅依赖路由是否存在。以下节选检索能力，另有 `chat` 和 `knowledge_bases`。

```json
{
  "schema_version": "1.0.0",
  "service": "yanyun-ai-translate",
  "api_version": "1.2.0",
  "capabilities": {
    "scoped_rag": {
      "version": "1.0.0",
      "method": "POST",
      "path": "/api/v1/rag/search",
      "scopes": ["global", "project", "special"],
      "server_resolved_collection": true,
      "legacy_unscoped_collection": true
    },
    "web_search": {
      "version": "1.0.0",
      "method": "POST",
      "path": "/api/v1/web-search",
      "providers": ["bocha"],
      "project_aware": true
    }
  }
}
```

---

## Translate — 翻译

### POST /translate — 单句/批量翻译

以 JSON 请求体提交待翻译文本列表，同步阻塞直到所有文本翻译完成后返回结果。单次请求上限 **5000 句**；超过请改用 `/translate/file`。

**请求体** `application/json`：

| 字段 | 类型 | 必填 | 默认 | 描述 |
|------|------|------|------|------|
| `texts` | `string[]` | 是 | — | 待翻译中文文本列表 |
| `source_lang` | `string` | 否 | 项目源语言或 `zh` | 源语言 |
| `target_lang` | `string` | 否 | 项目主目标语言或 `en` | 目标语言 |
| `protected_tokens` | `string[][]` | 否 | `null` | 按输入行提供必须保留的标记 |
| `batch_size` | `integer` | 否 | `50` | 每批次并发处理句数，范围 `[1, 500]` |
| `enable_rag` | `boolean` | 否 | `true` | 是否启用 RAG 检索增强 |
| `enable_web_search` | `boolean` | 否 | `false` | 项目与服务允许时，仅在术语未命中且 RAG 诊断显示弱召回时外搜 |
| `rag_threshold` | `float` | 否 | `RAG_THRESHOLD` | RAG 相似度阈值，范围 `[0.0, 1.0]` |
| `rag_top_k` | `integer` | 否 | `3` | RAG 返回最相似的前 K 条，范围 `[1, 10]` |
| `rag_collection` | `string \| null` | 否 | `null` | 指定 Qdrant collection 名，`null` 使用配置默认值 |
| `task_id` | `string \| null` | 否 | `null` | 自定义任务 ID，用于断点续传；不填则自动生成 16 位 hex |
| `content_types` | `(string \| null)[] \| null` | 否 | `null` | 与 `texts` 一一对应的内容类型预标注；有值则跳过 LLM 自动分类 |
| `dialog_mode` | `boolean` | 否 | `false` | 按 `dialog_ids` 聚合连续对话；提供非空 `dialog_ids` 时自动启用 |
| `dialog_ids` | `(string \| null)[] \| null` | 否 | `null` | 每句对话 ID |
| `speakers` | `(string \| null)[] \| null` | 否 | `null` | 每句实际说话人 |
| `times` | `(float \| null)[] \| null` | 否 | `null` | 每句排序时刻；不会进入 Prompt |
| `addressees` | `(string \| null)[] \| null` | 否 | `null` | 每句受话人 |
| `scene_ids` | `(string \| null)[] \| null` | 否 | `null` | 每句显式场景 ID |
| `relationship_stages` | `(string \| null)[] \| null` | 否 | `null` | 每句人物关系阶段 |
| `scene_tones` | `(string \| null)[] \| null` | 否 | `null` | 每句场景语气 |
| `context_notes` | `(string \| null)[] \| null` | 否 | `null` | 每句人工上下文备注 |

逐行参数与 `texts` 等长，长度不符返回 `422`。复用 `task_id` 时，输入、翻译参数和对话上下文需与原任务一致。发生冲突返回 `409` 并保留原进度。每个批次使用同一份术语快照。术语内容变化，或旧进度缺少本次需要的对话上下文或术语摘要时，请换用新的 `task_id`。

续传会重试失败行，并复核标记为成功的行。显式提供的 `protected_tokens` 必须按原顺序和次数保留。整组或对话重试会带上同组上下文，保留已通过复核的译文。术语候选按各自分类、备注和来源展示，结果中的 `terminology_used` 只记录本行命中。对话按时间排序，遇到冲突的显式文本类型时分段，译文按原始输入顺序返回。

JSON、文件翻译和手动检索的阈值省略时使用 `RAG_THRESHOLD`（默认 `0.85`），显式传入 `0` 有效。

单句、模板组和对话共用外搜规则。关闭 RAG 或代表句诊断失败时跳过外搜。模型返回空译文或无效的 `translation` 字段时，单句标记失败，模板组逐句重试，对话中未锁定的行整段标记失败。翻译记忆已锁定的行保留原译文。

**响应** `200 OK` → [BatchTranslateResponse](#batchtranslateresponse)

**示例**：

```bash
curl -X POST http://localhost:8000/api/v1/translate \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["剑出鞘，江湖乱。", "此去经年，再难相见。"],
    "enable_rag": true,
    "rag_threshold": 0.8,
    "rag_top_k": 3
  }'
```

```json
{
  "task_id": "a3f2c1b0e9d84f12",
  "total": 2,
  "completed": 2,
  "progress_pct": 100.0,
  "status": "completed",
  "results": [
    {
      "source": "剑出鞘，江湖乱。",
      "translation": "The sword leaves its scabbard; the jianghu falls into turmoil.",
      "status": "success",
      "content_type": "narrative",
      "terminology_used": [],
      "rag_references": [
        {
          "source": "剑出，天下变。",
          "target": "The sword drawn, the world changes.",
          "score": 0.87,
          "status": "Designer Reviewed"
        }
      ],
      "error_msg": null
    },
    {
      "source": "此去经年，再难相见。",
      "translation": "After this parting of years, it will be hard to meet again.",
      "status": "success",
      "content_type": "dialog",
      "terminology_used": [],
      "rag_references": null,
      "error_msg": null
    }
  ]
}
```

---

### POST /translate/file — 文件上传翻译

上传文件进行批量翻译，支持 `.txt` / `.csv` / `.xlsx` / `.xls` / `.json` 格式。支持**对话模式**（Dialog Mode），可整段对话一次 LLM 调用。

**请求体** `multipart/form-data`：

| 字段 | 类型 | 必填 | 默认 | 描述 |
|------|------|------|------|------|
| `file` | `file` | 是 | — | 待翻译文件，支持 `.txt/.csv/.xlsx/.xls/.json` |
| `batch_size` | `integer` | 否 | `50` | 每批次处理句数，范围 `[1, 500]` |
| `enable_rag` | `boolean` | 否 | `true` | 是否启用 RAG |
| `enable_web_search` | `boolean` | 否 | `false` | 外搜条件同 JSON 翻译请求 |
| `rag_threshold` | `float` | 否 | `RAG_THRESHOLD` | RAG 相似度阈值，范围 `[0.0, 1.0]` |
| `rag_top_k` | `integer` | 否 | `3` | RAG Top-K，范围 `[1, 10]` |
| `enable_cluster` | `boolean` | 否 | `true` | 是否启用结构聚类（整组翻译路径）；关闭后全部走单句路径 |
| `dialog_mode` | `boolean` | 否 | `false` | 对话模式：按 `id` 聚合，按 `time` 排序，整段一次 LLM 调用；project workbook layout 声明固定对话段时自动启用 |
| `project_id` | `string \| null` | 否 | `null` | 项目 profile ID；用于选择语言方向、style guide、RAG collection 和结构化上下文资产 |
| `rag_collection` | `string \| null` | 否 | `null` | 指定 Qdrant collection 名 |
| `task_id` | `string \| null` | 否 | `null` | 自定义任务 ID（断点续传） |

**响应** `200 OK` → [BatchTranslateResponse](#batchtranslateresponse)

**错误**：
- `400` — 文件格式不支持、文件内容为空、`dialog_mode=true` 但文件无 `id` 列
- `409` — 同一任务 ID 的输入或上下文与原任务冲突

**示例**：

```bash
# 普通文件翻译
curl -X POST http://localhost:8000/api/v1/translate/file \
  -F "file=@texts.xlsx" \
  -F "enable_rag=true" \
  -F "enable_cluster=true"

# 对话模式（文件需含 id/说话人/time 列）
curl -X POST http://localhost:8000/api/v1/translate/file \
  -F "file=@dialogs.xlsx" \
  -F "dialog_mode=true" \
  -F "task_id=my_dialog_task_001"
```

---

### GET /translate/task/{task_id} — 查询任务状态

查询已提交任务的进度和结果。任务执行中仅返回已完成的行，按原输入顺序排列，重复行按原出现次数计入进度。

**路径参数**：

| 参数 | 类型 | 描述 |
|------|------|------|
| `task_id` | `string` | 任务 ID |

**响应** `200 OK` → [BatchTranslateResponse](#batchtranslateresponse)

**错误**：
- `404` — 任务不存在

**示例**：

```bash
curl http://localhost:8000/api/v1/translate/task/a3f2c1b0e9d84f12
```

---

### GET /translate/task/{task_id}/csv — 导出 CSV

将指定任务的翻译结果导出为 CSV 文件（UTF-8 BOM，Excel 可直接打开）。

**路径参数**：

| 参数 | 类型 | 描述 |
|------|------|------|
| `task_id` | `string` | 任务 ID |

**响应** `200 OK`：

- Content-Type: `text/csv; charset=utf-8`
- Content-Disposition: `attachment; filename="{task_id}.csv"`

**CSV 列说明**：

| 列名 | 说明 |
|------|------|
| `source` | 原文 |
| `translation` | 译文 |
| `status` | `success` 或 `error` |
| `content_type` | AI 预分类的文本类型 |
| `terminology_used` | 命中的术语（JSON 字符串） |
| `rag_references` | RAG 参考例句（JSON 字符串） |
| `error_msg` | 错误信息（失败时） |

**错误**：
- `404` — 任务不存在

**示例**：

```bash
curl -o result.csv http://localhost:8000/api/v1/translate/task/a3f2c1b0e9d84f12/csv
```

---

## Terminology — 术语表

服务启动时会自动从 `data/terminology/` 目录加载术语表。可通过 API 动态上传追加/更新。
翻译流水线使用 Unicode 大小写不敏感匹配；术语按 source 长度降序排序，
同一起点优先最长术语。匹配区间不重叠，同一 source 不区分大小写去重，
同一术语在一段原文中多次出现也只向 Prompt 注入一次。

### POST /terminology/upload — 上传术语表

上传术语表文件，新术语追加入库，已存在的中文词条自动更新目标译文。

**请求体** `multipart/form-data`：

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `file` | `file` | 是 | 术语表文件，支持 `.xlsx` / `.xls` / `.csv` |

**文件列名要求**（自动识别以下别名，大小写不敏感）：

| 列 | 识别的列名 |
|----|-----------|
| 中文原文（必填）| `中文`、`原文`、`source`、`src`、`zh`、`zh_cn`、`chinese` |
| 英文译文（必填）| `英语`、`英文`、`译文`、`target`、`tgt`、`en`、`english` |
| 类型（可选）| `category`、`类型`、`分类` |
| 备注（可选）| `notes`、`note`、`备注`、`说明` |

> 若列名不匹配任何别名，退化为按列序取第 1 列为原文、第 2 列为译文。

**响应** `200 OK` → [TerminologyUploadResponse](#terminologyuploadresponse)

**错误**：
- `400` — 文件格式不支持、列数不足、内容为空

**示例**：

```bash
curl -X POST http://localhost:8000/api/v1/terminology/upload \
  -F "file=@术语表.xlsx"
```

```json
{
  "total": 1024,
  "added": 56,
  "updated": 12,
  "message": "术语表加载成功，previous_total=956, duplicates_skipped=3"
}
```

---

### GET /terminology — 查询术语表

分页查询当前内存中加载的所有术语。

**查询参数**：

| 参数 | 类型 | 默认 | 范围 | 描述 |
|------|------|------|------|------|
| `limit` | `integer` | `100` | `[1, 1000]` | 每页返回条数 |
| `offset` | `integer` | `0` | `≥ 0` | 偏移量 |

**响应** `200 OK` → [TerminologyListResponse](#terminologylistresponse)

**示例**：

```bash
# 查询前 50 条
curl "http://localhost:8000/api/v1/terminology?limit=50&offset=0"
```

```json
{
  "total": 1024,
  "items": [
    {
      "source": "燕云十六声",
      "target": "Yanyun: The Sixteen Sounds",
      "category": "游戏名",
      "notes": null
    }
  ]
}
```

---

## RAG — 双语语料库

RAG（Retrieval-Augmented Generation）模块使用 Qdrant 向量数据库存储双语语料，翻译时自动检索相似例句作为 LLM 参考。检索采用**混合检索**（Dense + BM25 + RRF 融合排序）策略，并按语料审校状态进行优先级加权排序。

### POST /rag/corpus/upload — 上传语料

上传双语语料并写入向量数据库。

**请求体** `multipart/form-data`：

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `file` | `file` | 是 | 双语语料文件，支持 `.xlsx` / `.xls` / `.csv` / `.json` |
| `collection` | `string \| null` | 否 | 目标 Qdrant collection 名，不填使用默认值；不存在时自动创建 |

**文件格式要求**：

| 列 | 识别的列名 |
|----|-----------|
| 中文原文（必填）| `中文`、`原文`、`source`、`src`、`zh` 等 |
| 英文译文（必填）| `英语`、`英文`、`译文`、`target`、`tgt`、`en` 等 |
| 上下文（可选）| `context`、`上下文`、`场景`、`scene`、`note`、`备注` |
| 审校状态（可选）| `status`、`状态`、`审校状态`、`review_status`、`级别` |

**审校状态优先级**（影响检索排序权重）：

| 状态值 | 权重 | 说明 |
|-------|------|------|
| `Designer Reviewed` | 1.00 | 最高质量，设计师审核 |
| `CQA_Done` | 0.97 | 文化 QA 完成 |
| `Done_LQA edited` | 0.94 | 语言 QA 编辑后完成 |
| `Done` | 0.90 | 已完成 |
| 其他 / 未填 | 0.85 | 默认 |

**JSON 格式示例**：

```json
[
  {
    "source": "侠之大者，为国为民。",
    "target": "The greatest of knights serve the nation and its people.",
    "context": "师父训诫场景",
    "status": "Designer Reviewed"
  }
]
```

**响应** `200 OK` → [CorpusUploadResponse](#corpusuploadresponse)

**错误**：
- `400` — 文件格式不支持、语料解析失败、内容为空

**示例**：

```bash
curl -X POST http://localhost:8000/api/v1/rag/corpus/upload \
  -F "file=@corpus.xlsx" \
  -F "collection=yanyun_v2"
```

```json
{
  "total": 5000,
  "indexed": 4998,
  "message": "语料入库成功，filename=corpus.xlsx"
}
```

---

### POST /rag/search — 手动检索测试

手动触发 RAG 检索。不传 `scope` 时保留旧版 `collection` 语义；传入
`scope` 后必须由服务端解析 collection，请求方不能同时传 `collection`。

**请求体** `application/json`：

| 字段 | 类型 | 必填 | 默认 | 描述 |
|------|------|------|------|------|
| `query` | `string` | 是 | — | 检索原文（中文） |
| `threshold` | `float` | 否 | `RAG_THRESHOLD` | 相似度阈值，范围 `[0.0, 1.0]` |
| `top_k` | `integer` | 否 | `3` | 返回最相似前 K 条，范围 `[1, 10]` |
| `collection` | `string \| null` | 否 | `null` | 仅旧版兼容；与 `scope` 互斥 |
| `scope` | `global \| project \| special \| null` | 否 | `null` | 服务端检索库作用域 |
| `project_id` | `string \| null` | 否 | `null` | 仅 `scope=project` 时必填 |

`global` 使用 `RAG_GLOBAL_COLLECTION`，`project` 使用项目 profile 的
`qdrant_collection`，`special` 使用 `RAG_SPECIAL_COLLECTION`。对应配置缺失时
拒绝检索（fail closed）；响应不返回 collection。

**响应** `200 OK` → [RAGSearchResponse](#ragsearchresponse)

**示例**：

```bash
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "剑出鞘，天下乱",
    "scope": "global",
    "threshold": 0.75,
    "top_k": 5
  }'
```

```json
{
  "query": "剑出鞘，天下乱",
  "scope": "global",
  "project_id": null,
  "total": 2,
  "results": [
    {
      "source": "剑出鞘，江湖乱。",
      "target": "The sword leaves its scabbard; the jianghu falls into turmoil.",
      "score": 0.92,
      "status": "Designer Reviewed"
    },
    {
      "source": "剑出，天下变。",
      "target": "The sword drawn, the world changes.",
      "score": 0.81,
      "status": "Done"
    }
  ]
}
```

**错误**：`422` 字段组合无效；`404 rag_project_not_found`；
`400 rag_project_invalid`；`503 rag_scope_not_configured`；`502 rag_upstream_error`。

---

## Web Search — 外部搜索

### POST /web-search — 手动外部搜索

复用 AIPE 现有 Bocha 搜索服务。传 `project_id` 时使用 profile 的
`web_search_prefix`，且 `allow_web_search=false` 的项目会拒绝请求。

| 字段 | 类型 | 必填 | 默认 | 描述 |
|------|------|------|------|------|
| `query` | `string` | 是 | — | 非空搜索文本 |
| `top_k` | `integer` | 否 | `3` | 范围 `[1, 10]`；返回数仍受服务端 snippet 上限约束 |
| `project_id` | `string \| null` | 否 | `null` | 项目 profile ID |
| `provider` | `string` | 否 | `auto` | 当前支持 `auto` / `bocha`；Bing/Google 等返回 `501` |

成功返回 [WebSearchResponse](#websearchresponse)。合法空结果仍返回
`200`，其中 `total=0` 且 `results=[]`。

**错误**：`403 web_search_forbidden`；`501 web_search_provider_not_supported`；
`503 web_search_not_configured`；`504 web_search_timeout`；
`503 web_search_rate_limited`；`502 web_search_upstream_error`；
`502 web_search_invalid_response`。错误响应为
`{"detail":{"code":"...","message":"..."}}`，不包含 API key、上游 URL 或上游正文。

---

## Style Guide — 风格指南

服务启动时会自动从 `data/style_guide/` 目录加载风格指南。

项目指南使用查询参数 `project_id` 和 `target_lang` 指定目标语种，适用于上传、预览和 `GET/PUT /style-guide/content` 正文编辑。未传目标语种时使用项目默认语种。多语种项目按语言分别保存，文件名和解析后的正文放在项目目录的 `style_guide.<lang>.json`。找不到专用指南时，旧版文件按开头的语种标记匹配，无唯一标记的旧文件保持共用（`legacy_shared=true`）。不带项目参数的全局指南不受影响。

### POST /style-guide/upload — 上传风格指南

上传风格指南文本文件，替换当前内存中已加载的内容。

**请求体** `multipart/form-data`：

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `file` | `file` | 是 | 风格指南文件，支持 `.txt` / `.md` / `.markdown` 和 `.docx`，最大 **100 MB**，需 UTF-8 编码 |

**响应** `200 OK` → [StyleGuideUploadResponse](#styleguideuploadresponse)

**错误**：
- `400` — 文件格式不支持、文件超过 100 MB、非 UTF-8 编码、内容为空

**示例**：

```bash
curl -X POST http://localhost:8000/api/v1/style-guide/upload \
  -F "file=@style_guide.md"
```

```json
{
  "filename": "style_guide.md",
  "char_count": 3842,
  "line_count": 127,
  "message": "风格指南加载成功 (loaded_at=2026-05-21T10:30:00)"
}
```

---

### GET /style-guide — 查询风格指南

查询当前已加载的风格指南信息。

**查询参数**：

| 参数 | 类型 | 默认 | 描述 |
|------|------|------|------|
| `full` | `boolean` | `false` | `true` 时在响应中附带完整规则正文；`false` 时只返回前 500 字预览 |

**响应** `200 OK` → [StyleGuideInfoResponse](#styleguideinforesponse)

**示例**：

```bash
# 仅查看预览
curl "http://localhost:8000/api/v1/style-guide"

# 获取完整规则
curl "http://localhost:8000/api/v1/style-guide?full=true"
```

```json
{
  "loaded": true,
  "filename": "style_guide.md",
  "char_count": 3842,
  "line_count": 127,
  "preview": "## 翻译风格要求\n\n1. 保持武侠 / 江湖 / 古风调性，避免现代口语...",
  "rules": null
}
```

---

## 数据模型

### BatchTranslateResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `task_id` | `string` | 任务唯一 ID（16 位 hex） |
| `total` | `integer` | 总句数 |
| `completed` | `integer` | 已完成句数 |
| `progress_pct` | `float` | 完成百分比（0.0 ~ 100.0） |
| `status` | `string` | `running` \| `completed` \| `resumed` |
| `results` | `TranslationResult[]` | 翻译结果列表 |

### TranslationResult

| 字段 | 类型 | 描述 |
|------|------|------|
| `source` | `string` | 原文 |
| `translation` | `string` | 译文 |
| `status` | `string` | `success` \| `error` |
| `content_type` | `string \| null` | AI 预分类的文本类型（如 `dialog`、`narrative`、`skill`） |
| `terminology_used` | `object[]` | 命中的术语列表，每项含 `source`、`target` 等字段 |
| `rag_references` | `object[] \| null` | RAG 检索到的参考例句（见 RAGSearchResult） |
| `error_msg` | `string \| null` | 翻译失败时的错误信息 |

### RAGSearchResult

| 字段 | 类型 | 描述 |
|------|------|------|
| `source` | `string` | 参考原文 |
| `target` | `string` | 参考译文 |
| `score` | `float` | 相似度分数 |
| `status` | `string \| null` | 该语料的审校状态 |

### RAGSearchResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `query` | `string` | 检索原文 |
| `scope` | `global \| project \| special \| null` | 作用域；`null` 为旧版模式 |
| `project_id` | `string \| null` | 项目作用域的 profile ID |
| `total` | `integer` | 命中总数 |
| `results` | `RAGSearchResult[]` | 检索结果列表 |

### WebSearchResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `query` | `string` | 搜索文本 |
| `provider` | `bocha` | 实际使用的 provider |
| `project_id` | `string \| null` | 可选项目 profile ID |
| `total` | `integer` | 结果数 |
| `results` | `WebSearchResult[]` | 标准化搜索结果 |

### WebSearchResult

| 字段 | 类型 | 描述 |
|------|------|------|
| `title` | `string` | 网页标题 |
| `snippet` | `string` | 截断后的搜索摘要 |
| `url` | `string` | 网页 URL |
| `site_name` | `string \| null` | 站点名 |
| `image_url` | `string \| null` | 可选图片 URL |
| `image_analysis` | `string \| null` | 可选图片分析 |

### CorpusUploadResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `total` | `integer` | 本次上传总条数 |
| `indexed` | `integer` | 成功写入向量库的条数 |
| `message` | `string` | 状态说明 |

### TerminologyUploadResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `total` | `integer` | 当前内存中术语总数 |
| `added` | `integer` | 本次新增条数 |
| `updated` | `integer` | 本次更新条数 |
| `message` | `string` | 状态说明，含重复跳过数 |

### TerminologyListResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `total` | `integer` | 术语总数 |
| `items` | `TermEntry[]` | 当前页术语列表 |

### TermEntry

| 字段 | 类型 | 描述 |
|------|------|------|
| `source` | `string` | 中文原文 |
| `target` | `string` | 英文译文 |
| `category` | `string \| null` | 类型（角色名 / 地名 / 物品 / 技能 等） |
| `notes` | `string \| null` | 备注 |

### StyleGuideUploadResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `filename` | `string` | 原始文件名 |
| `char_count` | `integer` | 规则字符数（去除首尾空白后） |
| `line_count` | `integer` | 规则行数 |
| `message` | `string` | 状态说明 |

### StyleGuideInfoResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `loaded` | `boolean` | 是否已加载 |
| `filename` | `string \| null` | 当前加载的文件名 |
| `char_count` | `integer` | 规则字符数 |
| `line_count` | `integer` | 规则行数 |
| `preview` | `string` | 规则前 500 字预览 |
| `rules` | `string \| null` | 完整规则正文（仅 `full=true` 时返回） |

---

## 文件格式说明

### 待翻译文本文件（`/translate/file`）

| 格式 | 说明 |
|------|------|
| `.txt` | 每行一句，UTF-8 编码，自动去除空行 |
| `.csv` / `.xlsx` / `.xls` | 需含原文列（`中文`/`原文`/`source` 等），可选 `content_type`/`文本类型` 列 |
| `.json` | 字符串数组 `["句子1", "句子2"]`，或对象数组 `[{"source": "...", "content_type": "..."}]` |

**对话模式额外列（`dialog_mode=true` 时需要）**：

| 列 | 识别名 | 说明 |
|----|--------|------|
| 对话 ID | `id`、`dialog_id`、`对话id`、`对话编号`、`dialogue_id` | 相同 ID 的行聚合为同一段对话 |
| 说话人 | `说话人`、`speaker`、`speaker_id`、`角色`、`角色信息 无需本地化`、`name`、`character`、`actor` | 当前行实际说话人；只匹配该角色的 voice 规则 |
| 时刻 | `time`、`时间`、`时刻`、`timestamp`、`t` | 数值型，用于对话内排序 |
| 受话人 | `addressee`、`addressee_id(s)`、`受话人`、`对话对象` | 当前行对话对象；用于人物与关系命中 |
| 场景 ID | `scene_id`、`Scene ID`、`场景ID`、`场景编号` | 优先精确匹配 profile 场景；缺失时再用原文 trigger 推断 |
| 关系阶段 | `relationship_stage`、`Relationship Stage`、`关系阶段` | 选择阶段性人物关系和语境规则 |
| 场景语气 | `scene_tone`、`Scene Tone`、`场景语气`、`情绪语气` | 选择语气规则 |
| 上下文备注 | `context_note`、`Context Note`、`上下文备注`、`语境备注`、`参考信息` | 最小必要的人工场景说明 |

所有对话上下文字段必须与原文逐行对齐；按 `time` 排序时会与对应原文一起移动。单行对话仍保留这些字段，再由 pipeline 委托给单句翻译。
常规 XLSX 按工作表顺序读取所有可见页，忽略空白页和隐藏页。多页文件的每个非空页都要有原文列，推荐使用 `source` 或源语言代码。缺列会报告页名并拒绝整次导入。若所选 profile 声明 `content_scope.workbook_layout`，服务会按指定 sheet、行范围和列位读取非标准客户模板，不再假定首个 sheet 的首行为表头。

### 术语表文件（`/terminology/upload`）

支持 `.xlsx` / `.xls` / `.csv`，必须含中文原文和英文译文两列（列名识别规则见上方接口说明）。重复中文词条自动跳过（保留首次出现）。

### 双语语料文件（`/rag/corpus/upload`）

支持 `.xlsx` / `.xls` / `.csv` / `.json`。JSON 格式需为对象数组，每个对象至少含 `source`（原文）和 `target`（译文）字段。可选 `context`（场景说明）和 `status`（审校状态）字段。

### 风格指南文件（`/style-guide/upload`）

支持 `.txt` / `.md` / `.markdown` 和 `.docx`，UTF-8 编码，文件大小上限 **100 MB**。内容会完整传入 LLM System Prompt。

---

## 环境变量配置

通过项目根目录 `.env` 文件配置（参考 `.env.example`）：

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `LLM_PROVIDER` | `openai` | LLM 提供商标识 |
| `LLM_MODEL` | `gpt-4o` | LLM 模型名称 |
| `LLM_API_KEY` | — | LLM API Key（必填） |
| `LLM_BASE_URL` | `null` | 自定义 LLM 接口 Base URL（OpenAI 兼容接口）|
| `LLM_TEMPERATURE` | `0.3` | 生成温度 |
| `LLM_TIMEOUT` | `60.0` | 单次 LLM 调用超时（秒） |
| `LLM_MAX_RETRIES` | `5` | LLM 调用最大重试次数 |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding 模型名称 |
| `EMBEDDING_DIMENSIONS` | `null` | Matryoshka 截断维度，`null` 使用模型默认（当前为 1024）|
| `EMBEDDING_API_KEY` | — | Embedding API Key（必填） |
| `EMBEDDING_BASE_URL` | `null` | 自定义 Embedding 接口 Base URL |
| `QDRANT_HOST` | `localhost` | Qdrant 服务地址 |
| `QDRANT_PORT` | `6333` | Qdrant 服务端口 |
| `QDRANT_COLLECTION` | `yanyun_corpus` | 默认向量 collection 名称 |
| `RAG_GLOBAL_COLLECTION` | — | `global` 作用域 collection；留空时拒绝该 scope |
| `RAG_SPECIAL_COLLECTION` | — | `special` 作用域 collection；留空时拒绝该 scope |
| `RAG_THRESHOLD` | `0.85` | 全局 RAG 相似度阈值（Dense 路召回阶段） |
| `RAG_TOP_K` | `3` | 全局 RAG Top-K |
| `RAG_DENSE_PREFETCH` | `20` | Dense 路送入 RRF 的候选数 |
| `RAG_SPARSE_PREFETCH` | `20` | BM25 路送入 RRF 的候选数 |
| `BATCH_SIZE` | `50` | 全局默认批次大小 |
| `MAX_CONCURRENT` | `5` | 批量任务最大并发工作单元数 |
| `BATCH_SLEEP` | `0.5` | 批次间休眠时间（秒） |
| `CLUSTER_ENABLED` | `true` | 是否启用结构聚类整组翻译 |
| `CLUSTER_PAIR_THRESHOLD` | `0.4` | 句对前后缀相似度合并阈值（粗筛） |
| `CLUSTER_MIN_COVERAGE` | `0.5` | 公共前后缀覆盖率门槛（细筛） |
| `CLUSTER_MAX_GROUP_SIZE` | `10` | 单次整组 LLM 调用最大句数 |
| `WEB_SEARCH_ENABLED` | `false` | 全局 Web Search 开关 |
| `BOCHA_API_KEY` | — | Bocha API key；不配置时薄接口返回 503 |
| `BOCHA_ENDPOINT` | `https://api.bocha.cn/v1/web-search` | Bocha 上游地址 |
| `BOCHA_TIMEOUT` | `8.0` | 单次上游超时秒数 |
| `BOCHA_MAX_RETRIES` | `1` | 429 / 5xx 的最大重试次数 |
| `WEB_SEARCH_MAX_CONCURRENT` | `4` | 上游全局并发上限 |
| `WEB_SEARCH_MAX_SNIPPETS` | `3` | 服务最多保留的摘要数 |
| `DATA_DIR` | `./data` | 数据目录（术语表、风格指南自动加载路径） |
| `PROGRESS_DIR` | `./data/progress` | 批量任务断点续传进度文件目录 |
