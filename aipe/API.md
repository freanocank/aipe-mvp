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

一次上传只接收一个文件。重复提交同名表单字段或同名查询参数会返回 `422`。翻译和配置请求含重复 JSON 键或非有限数值时也会拒绝。项目资源无法读取时请检查项目档案及其引用，翻译请求可能返回 `400 project_resource_invalid`。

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
| `texts` | `string[]` | 是 | — | 待翻译文本，1 至 5,000 行，更多行请使用文件上传 |
| `project_id` | `string` | 否 | `DEFAULT_PROJECT` | 选择项目档案，未配置默认项目时使用全局资源 |
| `source_lang` | `string` | 否 | 项目源语言或 `zh` | 源语言 |
| `target_lang` | `string` | 否 | 项目主目标语言或 `en` | 目标语言 |
| `protected_tokens` | `string[][]` | 否 | `null` | 按输入行提供必须保留的标记 |
| `batch_size` | `integer` | 否 | `BATCH_SIZE` | 每批次处理句数，范围 `[1, 500]` |
| `enable_rag` | `boolean` | 否 | `true` | 是否启用 RAG 检索增强 |
| `enable_web_search` | `boolean` | 否 | `false` | 项目与服务允许时，仅在术语未命中且 RAG 诊断显示弱召回时外搜 |
| `web_search_dense_threshold` | `float` | 否 | `WEB_SEARCH_DENSE_THRESHOLD` | 稠密召回弱匹配阈值，范围 `[0, 1]` |
| `enable_vision` | `boolean` | 否 | `true` | 实际发生外搜且有配图时可分析配图 |
| `use_tm_exact_match` | `boolean` | 否 | `false` | 在选中库内查找原文完全相同的译文，标记校验通过才直接采用，可独立于 `enable_rag` 启用 |
| `rag_threshold` | `float` | 否 | `RAG_THRESHOLD` | RAG 相似度阈值，范围 `[0.0, 1.0]` |
| `rag_top_k` | `integer` | 否 | `RAG_TOP_K` | RAG 返回最相似的前 K 条，范围 `[1, 10]` |
| `rag_collection` | `string \| null` | 否 | `null` | 指定 Qdrant collection 名，`null` 优先使用项目选择，未指定项目时使用配置默认值 |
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

逐行参数与 `texts` 等长，长度不符返回 `422`。省略 `dialog_mode` 且提供非空说话人、受话人、场景、关系阶段或备注时，自动按对话处理。没有对话 ID 的行独立翻译，相同原文也不合并。显式关闭对话模式且未传有效对话 ID 时，按普通文本处理。

自定义 `task_id` 最长 237 个 UTF-8 字节。不能是纯空白、`.` 或 `..`，不得含路径分隔符或不可打印字符。查询和下载时将任务名作为一个 URL 路径段进行编码。

同一进度目录中，一个 `task_id` 同时只能执行一次。任务仍在执行时重复提交返回 `409`，可继续查询进度。每个任务固定使用启动时加载的术语、风格和项目语境。项目文件更新后，新任务会重新检查文件版本。

续传会核对输入、对话上下文、翻译参数和资源摘要。模型、风格、语言偏好、术语、启用的检索库选择或有效检索阈值发生变化时，返回 `409` 并保留原进度。旧进度缺少资源摘要时仍可查询，重新翻译请换用新的 `task_id`。通过 AIPE 接口、语料导入和迁移脚本写入的同名向量库也会更新版本。写入和翻译进程须共享支持 POSIX 文件锁的进度目录。库正在更新、任务执行期间库版本改变或进度记录损坏时，服务会拒绝使用冲突数据。绕过引擎直接修改 Qdrant 不会更新版本，应改用新任务号。

续传会重试失败行，并复核标记为成功的行。显式提供的 `protected_tokens` 必须按原顺序和次数保留。自动识别的变量及标签会核对出现次数和成对标签的嵌套。未编号的 `%s`、`%d` 和自动编号的 `{}`、`{:.1f}` 分别保持各自的参数顺序，命名及显式编号的参数可以移动。`${user}` 与 `{user}` 分开校验，动态宽度和精度格式（如 `{score:.{precision}f}`）需完整保留。项目沿用完整旧版默认标签规则时，读取时自动采用修正后的默认规则，自定义规则保持原样。项目特有的标记可通过 `protected_tokens` 或项目标签规则保护。

整组或对话重试会带上同组上下文，保留已通过复核的译文。术语候选按各自分类、备注和来源展示，结果中的 `terminology_used` 只记录本行命中。对话按时间排序，遇到冲突的显式文本类型时分段，译文按原始输入顺序返回。

JSON、文件翻译和手动检索省略阈值或返回条数时使用 `RAG_THRESHOLD`（默认 `0.85`）和 `RAG_TOP_K`（默认 `3`）。阈值显式传入 `0` 有效。翻译请求省略批量大小和外搜阈值时使用 `BATCH_SIZE`（默认 `50`）和 `WEB_SEARCH_DENSE_THRESHOLD`（默认 `0.6`）。JSON 翻译的结构聚类开关由 `CLUSTER_ENABLED` 控制。

单句、模板组和对话共用外搜规则。关闭 RAG、代表句诊断失败或组内部分检索失败时跳过外搜。模型返回空译文或无效的 `translation` 字段时，单句标记失败，模板组逐句重试，对话中未锁定的行整段标记失败。翻译记忆已锁定的行保留原译文。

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
| `source_lang` | `string` | 否 | 项目源语言或 `zh` | 按指定语言读取原文列 |
| `target_lang` | `string` | 否 | 项目主目标语言或 `en` | 选择译文语言及项目资源 |
| `batch_size` | `integer` | 否 | `BATCH_SIZE` | 每批次处理句数，范围 `[1, 500]` |
| `enable_rag` | `boolean` | 否 | `true` | 是否启用 RAG |
| `enable_web_search` | `boolean` | 否 | `false` | 外搜条件同 JSON 翻译请求 |
| `web_search_dense_threshold` | `float` | 否 | `WEB_SEARCH_DENSE_THRESHOLD` | 稠密召回弱匹配阈值，范围 `[0, 1]` |
| `enable_vision` | `boolean` | 否 | `true` | 实际发生外搜且有配图时可分析配图 |
| `use_tm_exact_match` | `boolean` | 否 | `false` | 在选中库内查找原文完全相同的译文，标记校验通过才直接采用，可独立于 `enable_rag` 启用 |
| `rag_threshold` | `float` | 否 | `RAG_THRESHOLD` | RAG 相似度阈值，范围 `[0.0, 1.0]` |
| `rag_top_k` | `integer` | 否 | `RAG_TOP_K` | RAG Top-K，范围 `[1, 10]` |
| `enable_cluster` | `boolean` | 否 | `CLUSTER_ENABLED` | 普通文本是否按结构整组翻译，默认开启 |
| `dialog_mode` | `boolean` | 否 | 自动识别 | 按对话编号聚合，按 `time` 排序，提供 `true` 时要求至少一个有效对话编号 |
| `project_id` | `string \| null` | 否 | `DEFAULT_PROJECT` | 选择语言方向、风格指南、检索库和结构化语境 |
| `rag_collection` | `string \| null` | 否 | `null` | 指定 Qdrant collection 名 |
| `task_id` | `string \| null` | 否 | `null` | 自定义任务 ID（断点续传） |

省略 `dialog_mode` 时，专用对话编号会触发分组。普通 `id` 列还需要说话人、时间等对话线索，避免把行号当成对话。只有说话人等语境信息的行会保留语境并独立翻译。显式传入 `false` 可关闭自动识别。项目模板声明的固定对话段仍会生效。

**响应** `200 OK` → [BatchTranslateResponse](#batchtranslateresponse)

**错误**：
- `400` — 文件格式不支持、文件内容为空、`dialog_mode=true` 但文件无 `id` 列
- `409` — 同一任务 ID 正在执行，或输入、上下文、资源摘要与原任务冲突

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

查询已提交任务的进度和结果。任务执行中仅返回已有结果的行，按原输入顺序排列，重复行按原出现次数计入进度。`completed` 包括返回 `error` 的行，请逐行检查 `status`。

**路径参数**：

| 参数 | 类型 | 描述 |
|------|------|------|
| `task_id` | `string` | 任务 ID |

**响应** `200 OK` → [BatchTranslateResponse](#batchtranslateresponse)

**错误**：
- `404` — 任务不存在
- `409` — 进度记录损坏或不一致

**示例**：

```bash
curl http://localhost:8000/api/v1/translate/task/a3f2c1b0e9d84f12
```

---

### GET /translate/task/{task_id}/csv — 导出 CSV

将指定任务的翻译结果导出为 CSV 文件（UTF-8 BOM，Excel 可直接打开）。仍有行未完成时返回 `409`，避免导出时原文与译文错行。

**路径参数**：

| 参数 | 类型 | 描述 |
|------|------|------|
| `task_id` | `string` | 任务 ID |

**响应** `200 OK`：

- Content-Type: `text/csv; charset=utf-8`
- `Content-Disposition` 同时提供 ASCII 兼容文件名和 UTF-8 百分号编码的 `filename*`。

**CSV 列说明**：

| 列名 | 说明 |
|------|------|
| `source` | 原文 |
| `translation` | 译文 |
| `translation_reason` | 模型给出的翻译理由，可能为空 |
| `status` | `success` 或 `error` |
| `content_type` | AI 预分类的文本类型 |
| `terminology_used` | 命中的术语（JSON 字符串） |
| `rag_references` | RAG 参考例句（JSON 字符串） |
| `tm_exact_match_used` | 是否直接采用翻译记忆 |
| `tm_exact_match_source`、`tm_exact_match_target` | 精确命中的原译文 |
| `tm_exact_match_status`、`tm_exact_match_score` | 记忆条目的审校状态和分数 |
| `web_references`、`web_search_triggered` | 联网参考资料和是否触发搜索 |
| `image_analysis` | 搜索配图分析结果 |
| `error_msg` | 错误信息（失败时） |

**错误**：
- `404` — 任务不存在
- `409` — 进度记录损坏或不一致

**示例**：

```bash
curl -o result.csv http://localhost:8000/api/v1/translate/task/a3f2c1b0e9d84f12/csv
```

---

## Terminology — 术语表

服务启动时会自动从 `data/terminology/` 目录加载术语表。可通过 API 上传或替换。
术语匹配使用 Unicode NFC 规范化和大小写折叠。同一起点优先匹配最长术语，匹配区间不重叠。单句、整组和对话都会保留同一原文的不同译名，并分别提供分类、备注和表名。重复命中的同一个候选只向模型发送一次。未具名的旧表对仅大小写等拼写差异、分类与备注均相同的原文保留一种拼写。建议统一原文写法或使用具名表。

项目具名表通过 `POST /terminology/tables/upload?project_id=...&alias=...` 上传。可选查询参数 `target_lang` 指定通用译文列的语言，默认使用项目主目标语言。表名按 NFC、空白和大小写统一判断重名，重名时自动编号。通过 `GET /terminology/tables?project_id=...` 查看最终名称，使用 `DELETE /terminology/tables/{alias}?project_id=...` 撤回整张表，含斜杠的别名须保留完整路径。解除登记不会删除其他项目引用的原件。

旧式 `{"source":"月","target":"Moon"}` 按项目主目标语言读取。宽表使用 `{"source":"月","translations":{"en":"Moon"}}`。已登记的表文件丢失时，请先恢复文件，或撤销该登记。

### POST /terminology/upload — 上传术语表

上传会替换所选语言对的全局术语表。查询参数 `project_id` 指定项目时，只替换历史单表中对应目标语的内容，保留其他语言、具名术语表和关联库。可同时传入查询参数 `source_lang` 和 `target_lang` 选择语言对。原文和译文列可使用 `source`、`target` 或相应语种表头，下表以中译英为例。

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

> 无表头的双列数据可按原文、译文顺序读取。已有语种或字段标识时须能唯一识别方向，缺少相应列或方向冲突会拒绝导入。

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
  "total": 68,
  "added": 56,
  "updated": 12,
  "message": "术语表加载成功，previous_total=956, repeated_sources=3"
}
```

---

### GET /terminology — 查询术语表

按候选条目分页，同一原文的多种译名和不同语境分别占一条。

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

双语语料和单语参考的检索受 `RAG_SEARCH_TIMEOUT` 限制，默认 8 秒。若 Qdrant 的点查询遇到远端协议中断或读取连接错误，仅对受影响的只读请求重试一次，共用原超时预算，不重新生成向量。超时、取消、格式错误及写入不适用这次重试。

### 语料库管理和项目订阅

用 `POST /rag/libraries/upload` 上传具名库。表单需提供 `file`、`scope`（`global` 或 `special`）和 `name`。指定 `project_id` 时，按该项目的语言设置解析文件，按项目的正式编号记录归属。同一项目、同一作用域内的同名上传会追加到同一个库。

用 `GET /rag/libraries` 查看完整列表。`global_libraries` 按显示名排序，旧版字段 `global_library` 与默认检索一样，按登记顺序选择第一个启用的全局库。无法查询向量统计时，库状态为 `unknown`，此时不要用点数判断是否需要重新上传。

用 `PATCH /rag/libraries/{library_id}` 更新 `alias` 或 `disabled`。原始别名最多 120 个字符，合并多余空白后最多 100 个字符。传 `null` 清除别名。重名返回 `409`，无效输入返回 `422`，找不到库返回 `404`。停用后，后续翻译的主库和参考库都不会再检索该集合。

用 `PATCH /projects/{project_id}/rag-libraries` 提交 `library_ids`。从未设置时默认检索项目自己的集合，空列表表示不使用主语料库。删除项目前，若其他项目把所属库用作默认库、参考库或订阅库，接口会返回 `409`。先调整其他项目的引用再重试。正在导入或删除的资源可能暂时无法重新绑定。已删除的集合名称不能重新绑定或继续写入，请为新库选择新名称。

### POST /rag/corpus/upload — 上传语料

上传双语语料并写入向量数据库。

**请求体** `multipart/form-data`：

| 字段 | 类型 | 必填 | 描述 |
|------|------|------|------|
| `file` | `file` | 是 | 双语语料文件，支持 `.xlsx` / `.xls` / `.csv` / `.json` / `.tmx` |
| `collection` | `string \| null` | 否 | 目标 Qdrant collection 名，与 `project_id` 互斥 |
| `project_id` | `string` | 否 | 使用项目绑定的语料库，两者都省略则使用服务默认库 |
| `source_lang`、`target_lang` | `string` | 否 | 成对提供语言代码，项目模式省略时沿用档案 |
| `mode` | `string` | 否 | `sync` 同步，`async` 异步，`auto` 自动选择（默认） |

异步提交返回 `202` 和 `job_id`，通过 `GET /rag/imports/{job_id}` 读取进度，查看 `done`、`total` 和 `percent`。`status=succeeded` 才表示入库成功。同步响应中的 `indexed` 表示成功写入数。`auto` 在行数大于 `RAG_ASYNC_ROW_THRESHOLD`（默认 5,000）时异步，阈值小于等于零时始终异步。`RAG_ASYNC_ENABLED=false` 会使所有模式同步执行。同一库已有导入任务时返回 `409`。

**双语语料列名示例（中译英）**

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
| `query` | `string` | 是 | — | 检索原文 |
| `threshold` | `float` | 否 | `RAG_THRESHOLD` | 相似度阈值，范围 `[0.0, 1.0]` |
| `top_k` | `integer` | 否 | `RAG_TOP_K` | 返回最相似前 K 条，范围 `[1, 10]` |
| `collection` | `string \| null` | 否 | `null` | 仅旧版兼容；与 `scope` 互斥 |
| `scope` | `global \| project \| special \| null` | 否 | `null` | 服务端检索库作用域 |
| `project_id` | `string \| null` | 否 | `null` | 仅 `scope=project` 时必填 |

可选的 `source_lang` 和 `target_lang` 需成对提供。项目模式按档案勾选的库检索，未配置库列表时回退到项目 `qdrant_collection`，显式空列表表示不检索。停用的库不参与检索。全局与专用作用域优先解析已登记的库，未指定时按服务配置选择，无法解析时返回错误。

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
| `task_id` | `string` | 任务唯一 ID，未指定时生成 16 位十六进制字符串 |
| `total` | `integer` | 总句数 |
| `completed` | `integer` | 已有结果的行数，含失败行 |
| `progress_pct` | `float` | 完成百分比（0.0 ~ 100.0） |
| `status` | `string` | `running` \| `completed` \| `resumed-completed` |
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
| `translation_reason` | `string \| null` | 翻译理由 |
| `tm_exact_match_used` | `boolean` | 是否采用精确记忆 |
| `tm_exact_match_source`、`tm_exact_match_target`、`tm_exact_match_status` | `string \| null` | 精确记忆的原文、译文和审校状态 |
| `tm_exact_match_score` | `float \| null` | 精确记忆的分数 |
| `web_references` | `object[] \| null` | 联网参考 |
| `web_search_triggered` | `boolean \| null` | 是否触发外搜，未启用时可为空 |
| `image_analysis` | `string \| null` | 配图分析 |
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
| `collection` | `string \| null` | 目标库 |
| `job_id`、`status` | `string \| null` | 异步任务编号与状态 |
| `message` | `string` | 状态说明 |

### TerminologyUploadResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `total` | `integer` | 当前可用的候选总数，项目模式包括具名表和关联库 |
| `added` | `integer` | 本次上传中原文未出现过的候选条数 |
| `updated` | `integer` | 本次上传中原文已存在的候选条数 |
| `message` | `string` | 状态说明，含重复原文数 |

### TerminologyListResponse

| 字段 | 类型 | 描述 |
|------|------|------|
| `total` | `integer` | 术语总数 |
| `items` | `TermEntry[]` | 当前页术语列表 |

### TermEntry

| 字段 | 类型 | 描述 |
|------|------|------|
| `source` | `string` | 源语言原文 |
| `target` | `string` | 目标语言译文 |
| `category` | `string \| null` | 类型（角色名 / 地名 / 物品 / 技能 等） |
| `notes` | `string \| null` | 备注 |
| `table` | `string \| null` | 来源表名 |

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

`protected_tokens` 可指定逐行保护的标记。JSON 对象使用字符串数组，CSV 与 Excel 单元格使用 JSON 数组文本，例如 `["{n}","%s"]`。工作簿模板可通过 `protected_tokens_column` 指向该列。

**对话模式的额外列**

| 列 | 识别名 | 说明 |
|----|--------|------|
| 对话 ID | `id`、`dialog_id`、`对话id`、`对话编号`、`dialogue_id` | 相同 ID 的行聚合为同一段对话 |
| 说话人 | `说话人`、`speaker`、`speaker_id`、`角色`、`角色信息 无需本地化`、`name`、`character`、`actor` | 当前行实际说话人；只匹配该角色的 voice 规则 |
| 时刻 | `time`、`时间`、`时刻`、`timestamp`、`t` | 数值秒、Excel 时刻或 `HH:MM:SS`，支持小数秒，用于对话内排序 |
| 受话人 | `addressee`、`addressee_id(s)`、`受话人`、`对话对象` | 当前行对话对象；用于人物与关系命中 |
| 场景 ID | `scene_id`、`Scene ID`、`场景ID`、`场景编号` | 优先精确匹配 profile 场景；缺失时再用原文 trigger 推断 |
| 关系阶段 | `relationship_stage`、`Relationship Stage`、`关系阶段` | 选择阶段性人物关系和语境规则 |
| 场景语气 | `scene_tone`、`Scene Tone`、`场景语气`、`情绪语气` | 选择语气规则 |
| 上下文备注 | `context_note`、`Context Note`、`上下文备注`、`语境备注`、`参考信息` | 最小必要的人工场景说明 |

所有对话上下文字段必须与原文逐行对齐；按 `time` 排序时会与对应原文一起移动。单行对话仍保留这些字段，再由 pipeline 委托给单句翻译。
同一条语境规则的多个条件须在同一行同时成立。姓名和角色编号优先完整匹配，显式场景优先于对话编号和原文触发词。标为 `rejected` 或 `deprecated` 的事实、关系和规则不会注入提示词。

常规 XLSX 和 XLS 按工作表顺序读取所有可见页，忽略空白页和隐藏页。多页文件的每个非空页都要有原文列，推荐使用 `source` 或源语言代码。缺列会报告页名并拒绝整次导入。若所选 profile 声明 `content_scope.workbook_layout`，服务会按指定 sheet、行范围和列位读取非标准客户模板，不再假定首个 sheet 的首行为表头。

### 术语表文件（`/terminology/upload`）

支持 `.xlsx` / `.xls` / `.csv`，必须含原文和译文两列（列名识别规则见上方接口说明）。原文、译文、分类和备注均相同才去重。Excel 多工作表中没有显式分类的条目采用工作表名作为分类。CSV 中的 `NA`、`NULL` 等字面文本会保留。

### 双语语料文件（`/rag/corpus/upload`）

支持 `.xlsx` / `.xls` / `.csv` / `.json` / `.tmx`。按 [TMX 1.4b](https://www.ttt.org/oscarStandards/tmx/tmx14b.html) 的结构，译文来自 `body/tu/tuv/seg`，上层备注和属性不会拼入文本。AIPE 优先采用指定的语言对，其次读取翻译单元和文件头的 `srclang`。没有明确源语言时（包括 `*all*`）按可用语言变体的文件顺序选择，建议多语言 TMX 明确指定语言对。

JSON 格式需为对象数组，每个对象至少含 `source`（原文）和 `target`（译文）字段。可选 `context`（场景说明）和 `status`（审校状态）字段。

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
| `EMBEDDING_DIMENSIONS` | `null` | Matryoshka 截断维度，`null` 使用所选模型默认值|
| `EMBEDDING_API_KEY` | — | Embedding API Key（必填） |
| `EMBEDDING_BASE_URL` | `null` | 自定义 Embedding 接口 Base URL |
| `QDRANT_HOST` | `localhost` | Qdrant 服务地址 |
| `QDRANT_PORT` | `6333` | Qdrant 服务端口 |
| `QDRANT_COLLECTION` | `yanyun_corpus` | 默认向量 collection 名称 |
| `RAG_GLOBAL_COLLECTION` | — | `global` 作用域 collection；留空时拒绝该 scope |
| `RAG_SPECIAL_COLLECTION` | — | `special` 作用域 collection；留空时拒绝该 scope |
| `RAG_THRESHOLD` | `0.85` | 全局 RAG 相似度阈值（Dense 路召回阶段） |
| `RAG_TOP_K` | `3` | 全局 RAG Top-K |
| `RAG_ASYNC_ENABLED` | `true` | 是否允许后台导入 |
| `RAG_ASYNC_ROW_THRESHOLD` | `5000` | 自动模式的异步导入行数阈值 |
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
| `WEB_SEARCH_DENSE_THRESHOLD` | `0.6` | 外搜时判断稠密检索弱召回的阈值 |
| `BOCHA_API_KEY` | — | Bocha API key；不配置时薄接口返回 503 |
| `BOCHA_ENDPOINT` | `https://api.bocha.cn/v1/web-search` | Bocha 上游地址 |
| `BOCHA_TIMEOUT` | `8.0` | 单次上游超时秒数 |
| `BOCHA_MAX_RETRIES` | `1` | 429 / 5xx 的最大重试次数 |
| `WEB_SEARCH_MAX_CONCURRENT` | `4` | 上游全局并发上限 |
| `WEB_SEARCH_MAX_SNIPPETS` | `3` | 服务最多保留的摘要数 |
| `DATA_DIR` | `./data` | 数据目录（术语表、风格指南自动加载路径） |
| `PROGRESS_DIR` | `./data/progress` | 批量任务断点续传进度文件目录 |
