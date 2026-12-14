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
import logging
import math
import re
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import jieba
from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.config import Settings
from app.errors import TranslationError
from app.schemas.rag import (
    CorpusEntry,
    RAGSearchResult,
    status_to_rank,
    status_to_weight,
)
from app.services.llm_service import LLMService
from app.services.search_budget import bounded_search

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

# 仅保留 CJK / 英文 / 数字 token，过滤标点空白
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
    must_not = [
        models.FieldCondition(key="disabled", match=models.MatchValue(value=True))
    ]
    return models.Filter(must=conditions, must_not=must_not)


def _tokenize(text: str) -> list[str]:
    """中英混排分词；CJK 走 jieba，英文/数字保留原 token。"""
    if not text:
        return []
    raw = jieba.lcut(text, cut_all=False)
    return [t.lower() for t in raw if _TOKEN_KEEP.fullmatch(t)]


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


def _search_result(point: object, dense_vec: list[float]) -> RAGSearchResult:
    payload = getattr(point, "payload", None) or {}
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    return RAGSearchResult(
        source=str(payload.get("source", "")),
        target=str(payload.get("target", "")),
        score=float(getattr(point, "score", 0.0)),
        similarity=_cosine_similarity(dense_vec, _dense_vector(point) or []),
        status=payload.get("status") or None,
        content=payload.get("content") or None,
        context=payload.get("context") or None,
        metadata=metadata,
    )


def _dedup_by_source_target(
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


class RAGService:
    """双语语料 RAG 服务（hybrid 检索）。

    生命周期：进程内单例，``__init__`` 不做 IO；``index`` / ``search`` 首次调用前
    会 lazy 建好 collection（dense 维度从 embedding 探测得到）。
    """

    def __init__(self, settings: Settings, llm_svc: LLMService):
        self.settings = settings
        self.llm_svc = llm_svc
        self.collection = settings.qdrant_collection
        self.dense_threshold = settings.rag_threshold
        self.top_k = settings.rag_top_k
        self.dense_prefetch = settings.rag_dense_prefetch
        self.sparse_prefetch = settings.rag_sparse_prefetch

        self._client_instance: AsyncQdrantClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._vector_size: int | None = None
        self._collection_ready: set[str] = set()
        self._source_index_ready: set[str] = set()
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
        return self._client_instance

    # ---------- collection 初始化 ----------

    async def _ensure_collection(self, collection: str) -> None:
        """探测 embedding 维度并按需创建 hybrid collection（幂等）。

        若检测到旧版（单匿名向量）schema，抛错提示需 ``--reset`` 重灌。
        """
        if collection in self._collection_ready:
            return
        _ = self._client
        async with self._init_lock:
            if collection in self._collection_ready:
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
            except (UnexpectedResponse, ValueError):
                await self._create_hybrid_collection(collection)
                self._collection_ready.add(collection)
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
            self._collection_ready.add(collection)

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
        if collection in self._source_index_ready:
            return
        async with self._source_index_lock:
            if collection in self._source_index_ready:
                return
            info = await self._client.get_collection(collection)
            payload_schema = getattr(info, "payload_schema", None) or {}
            for field in (
                _SOURCE_PAYLOAD_FIELD,
                _SOURCE_LANG_PAYLOAD_FIELD,
                _TARGET_LANG_PAYLOAD_FIELD,
            ):
                if field in payload_schema:
                    continue
                await self._client.create_payload_index(
                    collection_name=collection,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
                logger.info(
                    "RAG payload index 已创建: collection=%s field=%s type=keyword",
                    collection,
                    field,
                )
            self._source_index_ready.add(collection)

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
        wait: bool = False,
        progress_cb=None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> int:
        """批量入库双语语料，返回成功入库条数。

        每批同时写入 dense 向量与 sparse 向量。多个批次通过信号量并发执行：
        embedding 网关的往返延迟（约 1~2 秒/次）远大于 Qdrant 写入，串行会
        让大语料耗时线性膨胀并撞上上层网关超时。
        """
        coll = collection or self.collection
        items = [e for e in entries if e.source and e.target]
        if not items:
            return 0

        await self._ensure_collection(coll)

        settings = self.settings
        size = batch_size or settings.rag_ingest_batch_size
        size = max(1, size)
        concurrency = max(1, settings.rag_ingest_concurrency)
        total = len(items)
        batches = [items[start : start + size] for start in range(0, total, size)]

        done = 0
        done_lock = asyncio.Lock()
        semaphore = asyncio.Semaphore(concurrency)

        async def _index_batch(batch: list[CorpusEntry]) -> None:
            nonlocal done
            sources = [e.source for e in batch]
            async with semaphore:
                try:
                    vectors = await self.llm_svc.embed_batch(sources)
                except TranslationError:
                    raise
                except Exception as exc:
                    raise TranslationError(f"[ERROR: AI_FAIL] embed_batch: {exc}") from exc

                points = []
                for e, vec in zip(batch, vectors, strict=True):
                    identity = (
                        e.idempotency_key
                        or f"{source_lang or ''}\x1f{target_lang or ''}\x1f"
                        f"{e.source}\x1f{e.target}\x1f{e.status or ''}"
                    )
                    payload = {
                        "source": e.source,
                        "target": e.target,
                        **({"source_lang": source_lang} if source_lang else {}),
                        **({"target_lang": target_lang} if target_lang else {}),
                        **({"context": e.context} if e.context else {}),
                        **(
                            {"status": e.status, "priority_rank": status_to_rank(e.status)}
                            if e.status
                            else {}
                        ),
                        **({"metadata": e.metadata} if e.metadata else {}),
                    }
                    if e.metadata.get("kind") == "knowledge_chunk":
                        payload["content"] = e.source
                        payload["disabled"] = bool(e.metadata.get("disabled", False))
                    points.append(
                        models.PointStruct(
                            # UUID 三元组：同一 (source, target) 允许因 status 不同而共存；
                            # 相同 (source, target, status) 重复上传幂等覆盖。
                            id=str(uuid.uuid5(_ID_NAMESPACE, identity)),
                            vector={
                                _VEC_DENSE: vec,
                                _VEC_SPARSE: _to_sparse(e.source),
                            },
                            payload=payload,
                        )
                    )
                await self._client.upsert(
                    collection_name=coll,
                    points=points,
                    wait=wait,
                )
            async with done_lock:
                done += len(batch)
                if progress_cb is not None:
                    progress_cb(done, total)

        tasks = [asyncio.create_task(_index_batch(batch)) for batch in batches]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # 任一批次失败时不再继续烧 embedding 配额，等在飞的批次收尾后原样抛出。
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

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
        offset = None
        while True:
            must = [
                models.FieldCondition(
                    key=_SOURCE_PAYLOAD_FIELD,
                    match=models.MatchAny(any=exact_sources),
                )
            ]
            must.extend(_language_conditions(source_lang, target_lang))
            points, next_offset = await self._client.scroll(
                collection_name=coll,
                scroll_filter=models.Filter(must=must),
                limit=_EXACT_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                matched_source = str(payload.get(_SOURCE_PAYLOAD_FIELD, ""))
                target = payload.get("target")
                if matched_source not in source_set or not target:
                    continue
                raw_by_source[matched_source].append(
                    RAGSearchResult(
                        source=matched_source,
                        target=str(target),
                        score=1.0,
                        similarity=1.0,
                        status=payload.get("status") or None,
                    )
                )
            if next_offset is None:
                break
            if next_offset == offset:
                raise TranslationError(
                    f"Qdrant exact-match scroll offset 未推进: collection={coll} offset={offset}"
                )
            offset = next_offset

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
        exclude_disabled: bool = False,
    ) -> list[RAGSearchResult]:
        """混合检索：dense 召回 + BM25 召回 → RRF 融合 → 返回 Top-K。

        - ``threshold`` 仅作用于 dense 路（cosine 下限）；融合后不再过滤。
        - ``collection`` 不填则用默认 collection。
        """
        if not query or not query.strip():
            return []

        coll = collection or self.collection
        expected_size = await self._read_collection_size(coll)
        if expected_size is None:
            return []

        thr = self.dense_threshold if threshold is None else threshold
        k = self.top_k if top_k is None else top_k

        try:
            dense_vec = await self.llm_svc.embed(query)
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"[ERROR: AI_FAIL] embed: {exc}") from exc

        if len(dense_vec) != expected_size:
            raise TranslationError("资料向量维度与当前模型不一致，请重新导入语料")

        sparse_vec = _to_sparse(query)

        # 过量召回：同一 (source, target) 可能因 status 不同存有多个点；
        # 多取 top_k * 3 候选，客户端去重后再返回 top_k。
        fetch_limit = max(k * 3, k + 10)

        resp = await self._client.query_points(
            collection_name=coll,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=_VEC_DENSE,
                    limit=self.dense_prefetch,
                    score_threshold=thr,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using=_VEC_SPARSE,
                    limit=self.sparse_prefetch,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit,
            query_filter=_language_filter(
                source_lang, target_lang, exclude_disabled=exclude_disabled
            ),
            with_payload=True,
            with_vectors=[_VEC_DENSE],
        )

        raw = [_search_result(point, dense_vec) for point in resp.points]
        return _dedup_by_source_target(raw, k)

    async def search_collections(
        self,
        query: str,
        collections: Sequence[str],
        *,
        threshold: float | None = None,
        top_k: int | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        exclude_disabled: bool = False,
    ) -> list[RAGSearchResult]:
        """在多个 collection 上检索，按分数合并后取 Top-K。

        一个项目可以勾选多个语料库（``ProjectProfile.rag_library_ids``）。逐个查
        再合并，而不是把所有人的向量倒进一个库——库是共享资产，各有各的归属。

        并发发出：库之间没有依赖，串行查会把延迟叠加成 N 倍。单个库失败只记一条
        日志并跳过，不让一个坏库把整次检索拖没。
        """
        targets = [item for item in dict.fromkeys(collections) if item]
        if not targets or not query or not query.strip():
            return []
        if len(targets) == 1:
            return await self.search(
                query,
                threshold=threshold,
                top_k=top_k,
                collection=targets[0],
                source_lang=source_lang,
                target_lang=target_lang,
                exclude_disabled=exclude_disabled,
            )
        k = self.top_k if top_k is None else top_k
        outcomes = await asyncio.gather(
            *(
                self.search(
                    query,
                    threshold=threshold,
                    top_k=k,
                    collection=collection,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    exclude_disabled=exclude_disabled,
                )
                for collection in targets
            ),
            return_exceptions=True,
        )
        if all(isinstance(outcome, BaseException) for outcome in outcomes):
            raise TranslationError("参考资料检索失败，请稍后重试") from outcomes[0]
        merged: list[RAGSearchResult] = []
        for collection, outcome in zip(targets, outcomes):
            if isinstance(outcome, BaseException):
                logger.warning("多库检索跳过 %s: %s", collection, outcome)
                continue
            merged.extend(outcome)
        merged.sort(key=lambda item: item.score, reverse=True)
        return merged[:k]

    @bounded_search
    async def search_with_diagnostics(
        self,
        query: str,
        threshold: float | None = None,
        top_k: int | None = None,
        collection: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
    ) -> tuple[list[RAGSearchResult], RAGDiagnostics]:
        """混合检索 + 诊断信息（dense top1 / sparse 命中数）。

        在原 RRF 融合查询基础上，并发再发两个独立的诊断查询：
        - dense-only top1（**不带** score_threshold，要看真实最高分）
        - sparse-only（按 ``sparse_prefetch`` 上限取 N，统计命中数）

        三路查询用 ``asyncio.gather`` 并发；诊断查询 ``with_payload=False``
        网络开销可忽略。失败时（任一查询出错）整体抛出 ``TranslationError``。
        """
        if not query or not query.strip():
            return [], RAGDiagnostics(dense_top1=None, sparse_hits=0)

        coll = collection or self.collection
        expected_size = await self._read_collection_size(coll)
        if expected_size is None:
            return [], RAGDiagnostics(dense_top1=None, sparse_hits=0)

        thr = self.dense_threshold if threshold is None else threshold
        k = self.top_k if top_k is None else top_k

        try:
            dense_vec = await self.llm_svc.embed(query)
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"[ERROR: AI_FAIL] embed: {exc}") from exc

        if len(dense_vec) != expected_size:
            raise TranslationError("资料向量维度与当前模型不一致，请重新导入语料")

        sparse_vec = _to_sparse(query)
        fetch_limit = max(k * 3, k + 10)
        language_filter = _language_filter(source_lang, target_lang)

        fusion_task = self._client.query_points(
            collection_name=coll,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=_VEC_DENSE,
                    limit=self.dense_prefetch,
                    score_threshold=thr,
                ),
                models.Prefetch(
                    query=sparse_vec,
                    using=_VEC_SPARSE,
                    limit=self.sparse_prefetch,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit,
            query_filter=language_filter,
            with_payload=True,
            with_vectors=[_VEC_DENSE],
        )
        dense_diag_task = self._client.query_points(
            collection_name=coll,
            query=dense_vec,
            using=_VEC_DENSE,
            limit=1,
            query_filter=language_filter,
            with_payload=False,
        )
        sparse_diag_task = self._client.query_points(
            collection_name=coll,
            query=sparse_vec,
            using=_VEC_SPARSE,
            limit=self.sparse_prefetch,
            query_filter=language_filter,
            with_payload=False,
        )

        fusion_resp, dense_resp, sparse_resp = await asyncio.gather(
            fusion_task, dense_diag_task, sparse_diag_task
        )

        raw = [_search_result(point, dense_vec) for point in fusion_resp.points]
        refs = _dedup_by_source_target(raw, k)

        dense_top1 = float(dense_resp.points[0].score) if dense_resp.points else None
        sparse_hits = len(sparse_resp.points)
        return refs, RAGDiagnostics(dense_top1=dense_top1, sparse_hits=sparse_hits)

    # ---------- 运维 / 调试辅助 ----------

    async def count(self, collection: str | None = None) -> int:
        """返回指定 collection 内的点数（人工抽查用）。"""
        coll = collection or self.collection
        await self._ensure_collection(coll)
        res = await self._client.count(collection_name=coll, exact=True)
        return int(res.count)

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
            except Exception as exc:
                logger.warning(
                    "读取 Qdrant collection 状态失败: %s: %s", collection.name, exc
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
        try:
            await self._client.delete_collection(coll)
            logger.warning("RAG collection 已删除: %s", coll)
        except (UnexpectedResponse, ValueError):
            pass
        self._collection_ready.discard(coll)
        self._source_index_ready.discard(coll)
        await self._ensure_collection(coll)

    async def delete_collection(self, collection: str) -> bool:
        """Delete a managed collection without recreating it."""
        try:
            deleted = await self._client.delete_collection(collection)
        except UnexpectedResponse as exc:
            if getattr(exc, "status_code", None) == 404:
                deleted = False
            else:
                raise
        self._collection_ready.discard(collection)
        self._source_index_ready.discard(collection)
        return bool(deleted)

    async def read_knowledge_file_points(self, collection: str, *, file_id: str, with_vectors: bool = False) -> list:
        points = []
        offset = None
        while True:
            page, next_offset = await self._client.scroll(
                collection_name=collection,
                scroll_filter=models.Filter(must=[models.FieldCondition(key="metadata.file_id", match=models.MatchValue(value=file_id))]),
                with_payload=True, with_vectors=with_vectors, limit=256, offset=offset,
            )
            points.extend(page)
            if next_offset is None:
                return points
            if next_offset == offset:
                raise TranslationError("知识库正文分页未推进")
            offset = next_offset

    async def restore_knowledge_file_points(self, collection: str, *, file_id: str, points: list) -> None:
        await self.delete_knowledge_file_points(collection, file_id=file_id)
        if points:
            await self._client.upsert(collection_name=collection, points=[models.PointStruct(id=item.id, vector=item.vector, payload=item.payload) for item in points], wait=True)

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
            await self._client.delete(
                collection_name=collection,
                points_selector=models.FilterSelector(filter=selector),
                wait=True,
            )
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
            await self._client.set_payload(
                collection_name=collection,
                payload={"disabled": disabled},
                points=selector,
                wait=True,
            )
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
