"""RAG 服务：双语语料入库 + 混合检索（dense + BM25 + RRF）+ 阈值过滤。

设计参考技术设计文档 §5.3，Day-N 升级为 hybrid：

- 向量库：Qdrant（async client），命名向量 ``dense``（cosine）+ ``sparse``（IDF/BM25）
- Dense embedding：复用 ``LLMService.embed_batch``（OpenAI 兼容协议）
- Sparse 端：jieba 中文分词 → token 哈希为 u32 索引；Qdrant 服务端按 ``Modifier.IDF``
  计算 IDF / BM25，无需自维护词表
- 检索：``query_points`` + ``Prefetch`` 双路召回 + ``FusionQuery(RRF)`` 融合
- ID 策略：``uuid5(source||target)``，重复入库幂等去重
- 阈值：cosine 阈值仅作用于 dense 路召回；融合后只用 ``top_k`` 控规模
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import unicodedata
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Coroutine, Iterable, Sequence
from dataclasses import dataclass
from itertools import groupby

import jieba
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import ApiException, UnexpectedResponse

from app.config import Settings
from app.errors import TranslationError
from app.schemas.rag import (
    CorpusEntry,
    RAGSearchResult,
    status_to_rank,
    status_to_weight,
)
from app.services.llm_service import LLMService
from app.services.search_budget import bounded_search, query_points_with_retry
from app.utils.progress_tracker import CorpusRevisions

logger = logging.getLogger(__name__)


# 与 (source, target) 一一对应的命名空间，保证不同部署/语料版本之间 ID 稳定。
_ID_NAMESPACE = uuid.UUID("0a8c1d8c-5e22-4f7a-9a5e-9c6f4a2d3b11")

# 入库批次大小与并发在 Settings 中配置（``rag_ingest_batch_size`` /
# ``rag_ingest_concurrency``），可按 embedding 网关的限流情况用环境变量调整。

# 命名向量名（与 collection schema 绑定，改名需重建 collection）
_VEC_DENSE = "dense"
_VEC_SPARSE = "sparse"
_SOURCE_PAYLOAD_FIELD = "source"
_SOURCE_LANG_PAYLOAD_FIELD = "source_lang"
_TARGET_LANG_PAYLOAD_FIELD = "target_lang"
_EXACT_SCROLL_PAGE_SIZE = 256

_TOKEN_KEEP = re.compile(r"[一-鿿0-9A-Za-z]+")


def _language_conditions(
    source_lang: str | None,
    target_lang: str | None,
) -> list[models.FieldCondition]:
    conditions: list[models.FieldCondition] = []
    if source_lang:
        conditions.append(
            models.FieldCondition(
                key=_SOURCE_LANG_PAYLOAD_FIELD,
                match=models.MatchValue(value=source_lang),
            )
        )
    if target_lang:
        conditions.append(
            models.FieldCondition(
                key=_TARGET_LANG_PAYLOAD_FIELD,
                match=models.MatchValue(value=target_lang),
            )
        )
    return conditions


def _language_filter(
    source_lang: str | None,
    target_lang: str | None,
    *,
    exclude_disabled: bool = False,
) -> models.Filter | None:
    conditions = _language_conditions(source_lang, target_lang)
    if not exclude_disabled:
        return models.Filter(must=conditions) if conditions else None
    # 停用的知识库文件保留向量与记录，但检索必须跳过它们。
    return _active_filter(conditions)


def _active_filter(conditions: list[models.FieldCondition]) -> models.Filter:
    disabled = models.FieldCondition(key="disabled", match=models.MatchValue(value=True))
    return models.Filter(must=conditions, must_not=[disabled])


def _tokenize(text: str) -> list[str]:
    """保留原有中英文分词，并按 Unicode 词界处理其他语言的字母与组合符。"""
    text = unicodedata.normalize("NFC", text)
    if not text:
        return []
    if all(char.isascii() or "一" <= char <= "鿿" or not char.isalnum()
           and not unicodedata.category(char).startswith("M") for char in text):
        return [t.lower() for t in jieba.lcut(text) if _TOKEN_KEEP.fullmatch(t)]

    def script(char: str) -> str:
        if "一" <= char <= "鿿":
            return "han"
        if char.isalnum() or unicodedata.category(char).startswith("M"):
            return "word"
        return "punctuation"

    tokens = []
    for kind, chars in groupby(text, key=script):
        if kind == "han":
            tokens.extend(jieba.lcut("".join(chars)))
        elif kind == "word":
            word = "".join(chars)
            if any(c.isalnum() for c in word):
                tokens.append(word.casefold())
    return tokens


def _hash_token(token: str) -> int:
    """token → u32 稀疏向量索引（md5 截断 4 字节）。"""
    return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:4], "big")


def _to_sparse(text: str) -> models.SparseVector:
    """文本 → SparseVector(indices=u32 hash, values=tf)。

    Qdrant 端开启 ``Modifier.IDF`` 时会自动按集合统计计算 IDF/BM25，
    客户端只需提供 token 频次（query 侧 tf 取 1 即可）。
    """
    tokens = _tokenize(text)
    if not tokens:
        # 空 sparse 向量 Qdrant 会拒绝；返回单一 dummy 索引避免 upsert/search 失败
        return models.SparseVector(indices=[0], values=[0.0])
    counter = Counter(_hash_token(t) for t in tokens)
    indices = list(counter.keys())
    values = [float(v) for v in counter.values()]
    return models.SparseVector(indices=indices, values=values)


@dataclass(frozen=True)
class RAGDiagnostics:
    """RAG 检索诊断信息，用于"弱召回兜底 web search"等触发判断。

    - ``dense_top1``: dense（cosine）路 top1 原始相似度；无召回时为 None
    - ``sparse_hits``: sparse（BM25）路返回的命中数（受 ``sparse_prefetch`` 上限）

    这两个诊断查询是独立于 RRF 融合路径的，因此 ``dense_top1`` 不受
    ``rag_threshold`` 影响（诊断查询不带 score_threshold）。
    """

    dense_top1: float | None
    sparse_hits: int


def _cosine_similarity(left: list[float], right: list[float]) -> float | None:
    """Return a UI-safe cosine score without treating a missing vector as RRF similarity."""
    if not left or len(left) != len(right):
        return None
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return None
    similarity = dot / (left_norm * right_norm)
    if not math.isfinite(similarity):
        return None
    return round(max(0.0, min(1.0, similarity)), 6)


def _dense_vector(point: object) -> list[float] | None:
    vectors = getattr(point, "vector", None)
    if not isinstance(vectors, dict):
        return None
    dense = vectors.get(_VEC_DENSE)
    if not isinstance(dense, list) or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in dense
    ):
        return None
    return [float(value) for value in dense]


def _search_result(
    point: object, dense_vec: list[float] | None, *, exclude_disabled: bool = True
) -> RAGSearchResult | None:
    """同一份持久化数据在混合检索和精确匹配中遵循相同的有效性规则。"""
    payload = getattr(point, "payload", None)
    if not isinstance(payload, dict) or (exclude_disabled and payload.get("disabled") is True):
        return None
    source, target = payload.get("source"), payload.get("target")
    if not isinstance(source, str) or not source.strip() or not isinstance(target, str) or not target.strip():
        return None

    def optional_text(name: str) -> str | None:
        value = payload.get(name)
        return value if isinstance(value, str) and value.strip() else None


    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return RAGSearchResult(
        source=source,
        target=target,
        score=float(getattr(point, "score", 0.0)) if dense_vec is not None else 1.0,
        similarity=_cosine_similarity(dense_vec, _dense_vector(point) or []) if dense_vec is not None else 1.0,
        status=optional_text("status"),
        content=optional_text("content"),
        context=optional_text("context"),
        metadata={
            k: v for k, v in metadata.items()
            if isinstance(k, str) and (v is None or isinstance(v, (str, int, bool))
                                       or isinstance(v, float) and math.isfinite(v))
        },
    )


def rank_references(
    results: list[RAGSearchResult], top_k: int
) -> list[RAGSearchResult]:
    """对 RRF 结果按 (source, target) 去重，再按加权分排序。

    去重规则（相同 source + target）：
    - 只保留 priority_rank 最小（质量最高）的那条；rank 相同时保留 RRF score 较高者。

    排序规则（不同 target 之间）：
    - adjusted_score = raw_score × status_weight
    - 高质量语料（Designer Reviewed=1.00 … 其他=0.85）在分数接近时自然排前，
      但不会完全压制相似度显著更高的低质量条目。
    - 对外返回的 score 仍是 RRF 原始分，加权仅用于排序，保持可解释性。
    """
    best: dict[tuple[str, str], RAGSearchResult] = {}
    for r in results:
        key = (r.source.strip(), r.target.strip())
        existing = best.get(key)
        if existing is None:
            best[key] = r
            continue
        r_rank = status_to_rank(r.status)
        e_rank = status_to_rank(existing.status)
        if r_rank < e_rank or (r_rank == e_rank and r.score > existing.score):
            best[key] = r
    return sorted(
        best.values(),
        key=lambda x: x.score * status_to_weight(x.status),
        reverse=True,
    )[:top_k]


def _dedup_exact_matches(
    results: list[RAGSearchResult], top_k: int
) -> list[RAGSearchResult]:
    """精确 source 命中结果去重排序。

    精确采用 TM 时，语义相似度已经是 100% source match；排序只看 TM 质量等级，
    同等级按 target 稳定排序，保证每次选择一致。
    """
    best_by_target: dict[str, RAGSearchResult] = {}
    for r in results:
        target_key = r.target.strip()
        existing = best_by_target.get(target_key)
        if existing is None or status_to_rank(r.status) < status_to_rank(
            existing.status
        ):
            best_by_target[target_key] = r
    return sorted(
        best_by_target.values(),
        key=lambda x: (status_to_rank(x.status), x.target.strip()),
    )[:top_k]


def corpus_identity(entry: CorpusEntry, source_lang: str | None, target_lang: str | None) -> str:
    if entry.idempotency_key:
        return entry.idempotency_key
    fields = (source_lang or "", target_lang or "", entry.source, entry.target, entry.status or "")
    # Keep existing point IDs for ordinary rows. Use an unambiguous encoding
    # when a field itself contains the legacy unit separator.
    if any("\x1f" in value for value in fields):
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    return "\x1f".join(fields)


def corpus_point_id(identity: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, identity))


async def scroll_pages(
    client: AsyncQdrantClient, collection: str, *, missing_ok: bool = False, **options,
) -> AsyncIterator[list[models.Record]]:
    """Preserve a single filter across pages, abort on cycles or a disappearing collection."""
    offset = None
    visited = set()
    while True:
        try:
            points, next_offset = await client.scroll(collection_name=collection, offset=offset, **options)
        except UnexpectedResponse as exc:
            if missing_ok and exc.status_code == 404 and offset is None:
                return
            raise
        if next_offset is not None and next_offset in visited:
            raise TranslationError("Qdrant scroll offset 未推进")
        yield points
        if next_offset is None:
            return
        visited.add(next_offset)
        offset = next_offset


def require_completed(result: models.UpdateResult) -> None:
    if getattr(result, "status", None) != models.UpdateStatus.COMPLETED:
        raise TranslationError("Qdrant 未确认语料写入完成，无法记录进度")


async def gather_or_cancel(requests: Iterable[Coroutine]) -> list:
    """Propagate the first error only after all outstanding provider calls have stopped."""
    tasks = [asyncio.create_task(request) for request in requests]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


class _QueryVectors:
    """一个查询的多个库共用同一组向量。空库不触发模型调用，不跨请求缓存。"""

    def __init__(self, query: str):
        self.query = query
        self._lock = asyncio.Lock()
        self._result: tuple[list[float], models.SparseVector] | None = None
        self._failed = False

    async def get(self, llm: LLMService) -> tuple[list[float], models.SparseVector]:
        async with self._lock:
            if self._failed:
                raise TranslationError("[ERROR: AI_FAIL] 查询向量生成失败")
            if self._result is None:
                try:
                    dense = await llm.embed(self.query)
                except Exception as exc:
                    self._failed = True
                    raise TranslationError("[ERROR: AI_FAIL] 查询向量生成失败") from exc
                self._result = dense, _to_sparse(self.query)
            return self._result


async def search_libraries(
    service: RAGService,
    query: str,
    collections: Sequence[str],
    *,
    threshold: float | None,
    top_k: int | None,
    source_lang: str | None,
    target_lang: str | None,
    diagnostics: bool = False,
    exclude_disabled: bool = True,
    failures: list[str] | None = None,
) -> tuple[list[RAGSearchResult], RAGDiagnostics | None]:
    """按库并发查询，同一译例只占一个名额。部分失败时不能断定弱召回。"""
    targets = list(dict.fromkeys(item for item in collections if item))
    if not targets or not query or not query.strip():
        return [], RAGDiagnostics(None, 0) if diagnostics else None
    options = {"threshold": threshold, "top_k": top_k, "source_lang": source_lang, "target_lang": target_lang}
    if len(targets) > 1:
        options["_vectors"] = _QueryVectors(query)

    async def read(collection: str) -> tuple[list[RAGSearchResult], RAGDiagnostics | None]:
        if diagnostics:
            return await service.search_with_diagnostics(query, collection=collection, **options)
        refs = await service.search(
            query, collection=collection, exclude_disabled=exclude_disabled, **options
        )
        return refs, None

    if len(targets) == 1:
        return await read(targets[0])
    outcomes = await asyncio.gather(*(read(name) for name in targets), return_exceptions=True)
    merged: list[RAGSearchResult] = []
    dense_scores: list[float] = []
    sparse_hits = 0
    errors = []
    for collection, outcome in zip(targets, outcomes, strict=True):
        if isinstance(outcome, Exception):
            logger.warning("多库检索跳过 %s: %s", collection, type(outcome).__name__)
            errors.append(outcome)
            if failures is not None:
                failures.append(collection)
            continue
        if isinstance(outcome, BaseException):
            raise outcome
        refs, diag = outcome
        merged.extend(refs)
        if diag is not None:
            sparse_hits += diag.sparse_hits
            if diag.dense_top1 is not None:
                dense_scores.append(diag.dense_top1)
    if len(errors) == len(targets):
        raise TranslationError("参考资料检索失败，请稍后重试") from errors[0]
    k = service.top_k if top_k is None else top_k
    diag = RAGDiagnostics(max(dense_scores, default=None), sparse_hits) if diagnostics and not errors else None
    return rank_references(merged, k), diag


class RAGService:
    """双语语料 RAG 服务（hybrid 检索）。

    生命周期：进程内单例，``__init__`` 不做 IO；``index`` / ``search`` 首次调用前
    会 lazy 建好 collection（dense 维度从 embedding 探测得到）。
    """

    def __init__(self, settings: Settings, llm_svc: LLMService):
        self.settings = settings
        self.llm_svc = llm_svc
        self.collection = settings.qdrant_collection
        self.revisions = CorpusRevisions(getattr(settings, "progress_dir", None))
        self.dense_threshold = settings.rag_threshold
        self.top_k = settings.rag_top_k
        self.dense_prefetch = settings.rag_dense_prefetch
        self.sparse_prefetch = settings.rag_sparse_prefetch

        self._client_instance: AsyncQdrantClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._vector_size: int | None = None
        self._collection_ready: dict[str, str | None] = {}
        self._source_index_ready: dict[str, str | None] = {}
        self._init_lock = asyncio.Lock()
        self._source_index_lock = asyncio.Lock()

    @property
    def _client(self) -> AsyncQdrantClient:
        loop = asyncio.get_running_loop()
        if self._client_instance is None or self._client_loop is not loop:
            self._client_instance = AsyncQdrantClient(
                host=self.settings.qdrant_host,
                port=self.settings.qdrant_port,
                timeout=30.0,
            )
            self._client_loop = loop
            self._init_lock = asyncio.Lock()
            self._source_index_lock = asyncio.Lock()
        return self._client_instance

    # ---------- collection 初始化 ----------

    async def _ensure_collection(self, collection: str) -> None:
        """探测 embedding 维度并按需创建 hybrid collection（幂等）。

        若检测到旧版（单匿名向量）schema，抛错提示需 ``--reset`` 重灌。
        """
        revision = self.revisions.current(collection)
        if collection in self._collection_ready and self._collection_ready[collection] == revision:
            return
        _ = self._client
        async with self._init_lock:
            revision = self.revisions.current(collection)
            if collection in self._collection_ready and self._collection_ready[collection] == revision:
                return

            if self._vector_size is None:
                probe = await self.llm_svc.embed("probe")
                self._vector_size = len(probe)
                logger.info(
                    "RAG embedding 维度探测: model=%s dim=%d",
                    self.settings.embedding_model,
                    self._vector_size,
                )

            try:
                info = await self._client.get_collection(collection)
            except UnexpectedResponse as exc:
                if exc.status_code != 404:
                    raise
                await self._create_hybrid_collection(collection)
                self._collection_ready[collection] = revision
                return

            # 校验已有 collection 是否为 hybrid schema
            vectors_cfg = info.config.params.vectors
            sparse_cfg = info.config.params.sparse_vectors
            if not isinstance(vectors_cfg, dict) or _VEC_DENSE not in vectors_cfg:
                raise TranslationError(
                    f"Qdrant collection '{collection}' 是旧版 schema（单匿名向量），"
                    "已不兼容 hybrid 检索；请用 `python -m scripts.ingest_corpus --reset` "
                    "重建 collection 并重新灌入语料。"
                )
            if not sparse_cfg or _VEC_SPARSE not in sparse_cfg:
                raise TranslationError(
                    f"Qdrant collection '{collection}' 缺少 sparse 向量 '{_VEC_SPARSE}'；"
                    "请用 `--reset` 重建 collection。"
                )
            existing_size = vectors_cfg[_VEC_DENSE].size
            if existing_size != self._vector_size:
                raise TranslationError(
                    f"Qdrant collection '{collection}' dense 维度 {existing_size} "
                    f"≠ 当前 embedding 维度 {self._vector_size}，请先 --reset 重建。"
                )
            logger.info("RAG hybrid collection 已存在: %s", collection)
            self._collection_ready[collection] = revision

    async def _read_collection_size(self, collection: str) -> int | None:
        """Reads never create collections or probe the embedding provider."""
        try:
            info = await self._client.get_collection(collection)
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return None
            raise
        if getattr(info, "points_count", None) == 0:
            return None
        vectors = info.config.params.vectors
        sparse = info.config.params.sparse_vectors
        if not isinstance(vectors, dict) or _VEC_DENSE not in vectors or not sparse or _VEC_SPARSE not in sparse:
            raise TranslationError("语料库格式不兼容，请重新导入语料")
        return vectors[_VEC_DENSE].size

    async def _ensure_source_payload_index(self, collection: str) -> None:
        revision = self.revisions.current(collection)
        if collection in self._source_index_ready and self._source_index_ready[collection] == revision:
            return
        client = self._client  # establishes the locks for the current loop
        async with self._source_index_lock:
            revision = self.revisions.current(collection)
            if collection in self._source_index_ready and self._source_index_ready[collection] == revision:
                return
            info = await client.get_collection(collection)
            payload_schema = getattr(info, "payload_schema", None) or {}
            for field in (
                _SOURCE_PAYLOAD_FIELD,
                _SOURCE_LANG_PAYLOAD_FIELD,
                _TARGET_LANG_PAYLOAD_FIELD,
            ):
                if field in payload_schema:
                    continue
                try:
                    await client.create_payload_index(
                        collection_name=collection,
                        field_name=field,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                        wait=True,
                    )
                except (PermissionError, UnexpectedResponse) as exc:
                    if isinstance(exc, UnexpectedResponse) and exc.status_code != 403:
                        raise
                    # 创建索引仅为加速。只读连接继续使用相同过滤条件查询。
                    logger.info("只读语料库跳过创建索引: collection=%s", collection)
                    break
                logger.info(
                    "RAG payload index 已创建: collection=%s field=%s type=keyword",
                    collection,
                    field,
                )
            self._source_index_ready[collection] = revision

    async def _create_hybrid_collection(self, collection: str) -> None:
        await self._client.create_collection(
            collection_name=collection,
            vectors_config={
                _VEC_DENSE: models.VectorParams(
                    size=self._vector_size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                ),
            },
            sparse_vectors_config={
                _VEC_SPARSE: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                ),
            },
            hnsw_config=models.HnswConfigDiff(on_disk=True),
            on_disk_payload=True,
        )
        logger.info(
            "RAG hybrid collection 已创建: %s (dense_dim=%d cosine, sparse=BM25/IDF, on_disk=True)",
            collection,
            self._vector_size,
        )

    # ---------- 入库 ----------

    async def index(
        self,
        entries: list[CorpusEntry] | Iterable[CorpusEntry],
        *,
        collection: str | None = None,
        batch_size: int | None = None,
        wait: bool = True,
        progress_cb=None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> int:
        """在固定数量的 worker 中写入语料，默认等写入完成才上报进度。

        计数以有效输入行数为准。同一批上传中重复的 point 按文件顺序取最后一行，
        避免不同批次的请求完成顺序改变最终的 context 或 metadata。
        """
        coll = collection or self.collection
        latest: dict[str, CorpusEntry] = {}
        counts: Counter[str] = Counter()
        for item in entries:
            if not item.source.strip() or not item.target.strip():
                continue
            identity = corpus_identity(item, source_lang, target_lang)
            latest[identity] = item
            counts[identity] += 1
        if not latest:
            return 0
        size = max(1, batch_size or self.settings.rag_ingest_batch_size)
        concurrency = max(1, self.settings.rag_ingest_concurrency)
        total = counts.total()
        ids = list(latest)
        offsets = range(0, len(ids), size)
        starts = iter(offsets)
        done = 0

        async def worker() -> None:
            nonlocal done
            for start in starts:
                batch = ids[start:start + size]
                try:
                    vectors = await self.llm_svc.embed_batch([latest[key].source for key in batch])
                except TranslationError:
                    raise
                except Exception as exc:
                    raise TranslationError("[ERROR: AI_FAIL] embed_batch: 批量向量生成失败") from exc

                points = []
                for key, vec in zip(batch, vectors, strict=True):
                    entry = latest[key]
                    payload = {
                        "source": entry.source,
                        "target": entry.target,
                        **({"source_lang": source_lang} if source_lang else {}),
                        **({"target_lang": target_lang} if target_lang else {}),
                        **({"context": entry.context} if entry.context else {}),
                        **({"status": entry.status, "priority_rank": status_to_rank(entry.status)} if entry.status else {}),
                        **({"metadata": entry.metadata} if entry.metadata else {}),
                    }
                    if entry.metadata.get("kind") == "knowledge_chunk":
                        payload["content"] = entry.source
                        payload["disabled"] = bool(entry.metadata.get("disabled", False))
                    points.append(models.PointStruct(
                        id=corpus_point_id(key),
                        vector={_VEC_DENSE: vec, _VEC_SPARSE: _to_sparse(entry.source)},
                        payload=payload,
                    ))
                result = await self._client.upsert(collection_name=coll, points=points, wait=wait)
                if wait:
                    require_completed(result)
                # No suspension between incrementing and notifying the caller.
                done += sum(counts[key] for key in batch)
                if progress_cb is not None:
                    progress_cb(done, total)

        with self.revisions.writing(coll):
            await self._ensure_collection(coll)
            await gather_or_cancel(worker() for _ in range(min(len(offsets), concurrency)))
        logger.info(
            "RAG 入库完成: total=%d collection=%s batch_size=%d concurrency=%d",
            done,
            coll,
            size,
            concurrency,
        )
        return done

    # ---------- 检索 ----------

    async def find_exact_source_matches(
        self,
        source: str,
        *,
        collection: str | None = None,
        top_k: int | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> list[RAGSearchResult]:
        """按 payload.source 做完全一致匹配，不调用 embedding。

        这个路径用于“直接采用 TM 100% match”开关：如果命中，pipeline 会直接使用
        target 并跳过 LLM 翻译；如果 collection 不存在或 Qdrant 异常，异常交给调用方
        降级处理。
        """
        exact_source = (source or "").strip()
        if not exact_source:
            return []
        matches = await self.find_exact_source_matches_many(
            [exact_source],
            collection=collection,
            top_k=top_k,
            source_lang=source_lang,
            target_lang=target_lang,
        )
        return matches[exact_source]

    @bounded_search
    async def find_exact_source_matches_many(
        self,
        sources: Iterable[str],
        *,
        collection: str | None = None,
        top_k: int | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> dict[str, list[RAGSearchResult]]:
        """批量查询完全一致的 payload.source；分页收齐后再按 TM 质量排序。"""
        exact_sources = list(
            dict.fromkeys(
                (source or "").strip() for source in sources if (source or "").strip()
            )
        )
        if not exact_sources:
            return {}

        coll = collection or self.collection
        k = self.top_k if top_k is None else top_k
        if k <= 0:
            return {source: [] for source in exact_sources}

        await self._ensure_source_payload_index(coll)
        source_set = set(exact_sources)
        raw_by_source: dict[str, list[RAGSearchResult]] = {
            source: [] for source in exact_sources
        }
        must = [
            models.FieldCondition(key=_SOURCE_PAYLOAD_FIELD, match=models.MatchAny(any=exact_sources)),
            *_language_conditions(source_lang, target_lang),
        ]
        async for points in scroll_pages(
            self._client, coll, scroll_filter=_active_filter(must), limit=_EXACT_SCROLL_PAGE_SIZE,
            with_payload=True, with_vectors=False,
        ):
            for point in points:
                hit = _search_result(point, None)
                if hit is not None and hit.source in source_set:
                    raw_by_source[hit.source].append(hit)

        return {
            source: _dedup_exact_matches(raw_by_source[source], k)
            for source in exact_sources
        }

    @bounded_search
    async def search(
        self,
        query: str,
        threshold: float | None = None,
        top_k: int | None = None,
        collection: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        exclude_disabled: bool = True,
        *,
        _vectors: _QueryVectors | None = None,
    ) -> list[RAGSearchResult]:
        """混合检索。阈值只作用于 dense 召回，融合后按审校质量排序。"""
        refs, _ = await self._hybrid_search(
            _vectors or _QueryVectors(query), threshold, top_k, collection,
            source_lang, target_lang, diagnostics=False, exclude_disabled=exclude_disabled,
        )
        return refs

    async def search_collections(
        self,
        query: str,
        collections: Sequence[str],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        exclude_disabled: bool = True,
        failures: list[str] | None = None,
    ) -> list[RAGSearchResult]:
        """并发检索项目选中的库，保留部分成功的译例。"""
        refs, _ = await search_libraries(
            self, query, collections, threshold=threshold, top_k=top_k,
            source_lang=source_lang, target_lang=target_lang,
            exclude_disabled=exclude_disabled, failures=failures,
        )
        return refs

    @bounded_search
    async def search_with_diagnostics(
        self,
        query: str,
        threshold: float | None = None,
        top_k: int | None = None,
        collection: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        *,
        _vectors: _QueryVectors | None = None,
    ) -> tuple[list[RAGSearchResult], RAGDiagnostics]:
        """混合检索并查询未应用阈值的 dense top1 和真实的 sparse 命中数。"""
        return await self._hybrid_search(
            _vectors or _QueryVectors(query), threshold, top_k, collection,
            source_lang, target_lang, diagnostics=True, exclude_disabled=True,
        )

    async def _hybrid_search(
        self,
        vectors: _QueryVectors,
        threshold: float | None,
        top_k: int | None,
        collection: str | None,
        source_lang: str | None,
        target_lang: str | None,
        *,
        diagnostics: bool,
        exclude_disabled: bool,
    ) -> tuple[list[RAGSearchResult], RAGDiagnostics]:
        empty = RAGDiagnostics(None, 0)
        k = self.top_k if top_k is None else top_k
        if not vectors.query or not vectors.query.strip() or k <= 0:
            return [], empty
        coll = collection or self.collection
        expected_size = await self._read_collection_size(coll)
        if expected_size is None:
            return [], empty
        dense, sparse = await vectors.get(self.llm_svc)
        if len(dense) != expected_size:
            raise TranslationError("资料向量维度与当前模型不一致，请重新导入语料")

        filters = _language_filter(source_lang, target_lang, exclude_disabled=exclude_disabled)
        prefetch = [models.Prefetch(
            query=dense, using=_VEC_DENSE, limit=self.dense_prefetch,
            score_threshold=self.dense_threshold if threshold is None else threshold,
        )]
        # 空分词的 0 权重占位向量只用于入库，不能算作 BM25 命中。
        has_sparse = any(sparse.values)
        if has_sparse:
            prefetch.append(models.Prefetch(query=sparse, using=_VEC_SPARSE, limit=self.sparse_prefetch))
        client = self._client
        requests = [query_points_with_retry(
            client,
            collection_name=coll, prefetch=prefetch, query_filter=filters,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=max(k * 3, k + 10), with_payload=True, with_vectors=[_VEC_DENSE],
        )]
        if diagnostics:
            requests.append(query_points_with_retry(
                client,
                collection_name=coll, query=dense, using=_VEC_DENSE, limit=1,
                query_filter=filters, with_payload=False,
            ))
            if has_sparse:
                requests.append(query_points_with_retry(
                    client,
                    collection_name=coll, query=sparse, using=_VEC_SPARSE, limit=self.sparse_prefetch,
                    query_filter=filters, with_payload=False,
                ))
        responses = await gather_or_cancel(requests)
        raw = [
            hit for point in responses[0].points
            if (hit := _search_result(point, dense, exclude_disabled=exclude_disabled)) is not None
        ]
        refs = rank_references(raw, k)
        if not diagnostics:
            return refs, empty
        best = responses[1].points
        return refs, RAGDiagnostics(
            dense_top1=float(best[0].score) if best else None,
            sparse_hits=len(responses[2].points) if has_sparse else 0,
        )

    # ---------- 运维 / 调试辅助 ----------

    async def count(self, collection: str | None = None) -> int:
        """返回指定 collection 内的点数（人工抽查用）。"""
        coll = collection or self.collection
        try:
            # A count must not create an empty collection or require an embedding key.
            info = await self._client.get_collection(coll)
            if info.points_count == 0:
                return 0
            res = await self._client.count(collection_name=coll, exact=True)
            return int(res.count)
        except UnexpectedResponse as exc:
            if exc.status_code == 404:
                return 0
            raise

    async def list_collections(self) -> list[dict]:
        """List Qdrant collections without creating or mutating any collection."""
        response = await self._client.get_collections()
        items: list[dict] = []
        for collection in sorted(response.collections, key=lambda item: item.name):
            try:
                info = await self._client.get_collection(collection.name)
                vectors_cfg = info.config.params.vectors
                sparse_cfg = info.config.params.sparse_vectors
                compatible = (
                    isinstance(vectors_cfg, dict)
                    and _VEC_DENSE in vectors_cfg
                    and bool(sparse_cfg)
                    and _VEC_SPARSE in sparse_cfg
                )
                raw_status = getattr(info, "status", "unknown")
                status_value = getattr(raw_status, "value", str(raw_status))
                items.append(
                    {
                        "name": collection.name,
                        "points_count": int(getattr(info, "points_count", 0) or 0),
                        "status": status_value,
                        "compatible": compatible,
                    }
                )
            except (ApiException, OSError, ValueError, RuntimeError, AttributeError, TypeError) as exc:
                logger.warning(
                    "读取 Qdrant collection 状态失败: %s: %s", collection.name, type(exc).__name__
                )
                items.append(
                    {
                        "name": collection.name,
                        "points_count": 0,
                        "status": "error",
                        "compatible": False,
                    }
                )
        return items

    async def reset_collection(self, collection: str | None = None) -> None:
        """删除并重建 collection（CLI 入库脚本可选调用，谨慎使用）。"""
        coll = collection or self.collection
        with self.revisions.writing(coll):
            if await self.delete_collection(coll):
                logger.warning("RAG collection 已删除: %s", coll)
            await self._ensure_collection(coll)

    async def delete_collection(self, collection: str) -> bool:
        """Delete a managed collection without recreating it."""
        try:
            with self.revisions.writing(collection):
                deleted = await self._client.delete_collection(collection)
        except UnexpectedResponse as exc:
            if getattr(exc, "status_code", None) == 404:
                deleted = False
            else:
                raise
        self._collection_ready.pop(collection, None)
        self._source_index_ready.pop(collection, None)
        return bool(deleted)

    async def read_knowledge_file_points(self, collection: str, *, file_id: str, with_vectors: bool = False) -> list:
        points = []
        file_filter = models.Filter(must=[
            models.FieldCondition(key="metadata.file_id", match=models.MatchValue(value=file_id))
        ])
        async for page in scroll_pages(
            self._client, collection, missing_ok=True, scroll_filter=file_filter,
            with_payload=True, with_vectors=with_vectors, limit=256,
        ):
            points.extend(page)
        return points

    async def restore_knowledge_file_points(self, collection: str, *, file_id: str, points: list) -> None:
        await self.delete_knowledge_file_points(collection, file_id=file_id)
        if points:
            restored = [models.PointStruct(id=item.id, vector=item.vector, payload=item.payload) for item in points]
            with self.revisions.writing(collection):
                result = await self._client.upsert(collection_name=collection, points=restored, wait=True)
                require_completed(result)

    async def delete_knowledge_file_points(self, collection: str, *, file_id: str, from_chunk: int | None = None) -> bool:
        """Remove every knowledge chunk that came from one uploaded file.

        Knowledge chunks carry ``metadata.file_id``, so a payload filter removes
        exactly that file's vectors and leaves the rest of the collection intact.
        Returns ``False`` when the collection itself is already gone.
        """

        if not file_id:
            raise ValueError("file_id is required")
        selector = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.file_id",
                    match=models.MatchValue(value=file_id),
                )
            ]
        )
        if from_chunk is not None:
            selector.must.append(models.FieldCondition(key="metadata.chunk_index", range=models.Range(gte=from_chunk)))
        try:
            with self.revisions.writing(collection):
                result = await self._client.delete(
                    collection_name=collection,
                    points_selector=models.FilterSelector(filter=selector),
                    wait=True,
                )
                require_completed(result)
        except UnexpectedResponse as exc:
            if getattr(exc, "status_code", None) == 404:
                return False
            raise
        return True

    async def set_knowledge_file_disabled(
        self, collection: str, *, file_id: str, disabled: bool
    ) -> bool:
        """Flip the retrieval flag on one uploaded file's chunks.

        Disabling keeps the registry record and the vectors, but marks every
        chunk so retrieval skips it; re-enabling is the same call in reverse.
        """

        if not file_id:
            raise ValueError("file_id is required")
        selector = models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.file_id",
                    match=models.MatchValue(value=file_id),
                )
            ]
        )
        try:
            with self.revisions.writing(collection):
                result = await self._client.set_payload(
                    collection_name=collection,
                    payload={"disabled": disabled},
                    points=selector,
                    wait=True,
                )
                require_completed(result)
        except UnexpectedResponse as exc:
            if getattr(exc, "status_code", None) == 404:
                return False
            raise
        return True

    async def aclose(self) -> None:
        if self._client_instance is None:
            return
        try:
            await self._client_instance.close()
        finally:
            self._client_instance = None
            self._client_loop = None
            self._init_lock = asyncio.Lock()
            self._source_index_lock = asyncio.Lock()


# ---------- 模块级单例 ----------

_singleton: RAGService | None = None


def get_rag_service() -> RAGService:
    """全局单例。配置变更需重启服务。"""
    global _singleton
    if _singleton is None:
        from app.config import get_settings
        from app.dependencies import get_llm_service

        _singleton = RAGService(get_settings(), get_llm_service())
    return _singleton


def reset_rag_service() -> None:
    """测试用：清空单例状态。"""
    global _singleton
    _singleton = None


async def close_rag_service() -> None:
    global _singleton
    if _singleton is not None:
        await _singleton.aclose()
        _singleton = None


__all__ = [
    "RAGDiagnostics",
    "RAGService",
    "close_rag_service",
    "get_rag_service",
    "reset_rag_service",
]
