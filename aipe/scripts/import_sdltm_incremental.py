"""Incrementally import SDLTM files into the RAG Qdrant collection.

The important property is that existing TM pairs are reconciled before any
embedding call is made. Exact or better existing entries are skipped; lower
quality existing entries are upgraded by reusing their dense vector.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

STATUS_RANK: dict[str, int] = {
    "Designer Reviewed": 1,
    "CQA_Done": 2,
    "Done_LQA edited": 3,
    "Done": 4,
}

_DEFAULT_PROGRESS = Path("data/progress/sdltm_incremental_import_20260629.json")
_DEFAULT_BATCH_SIZE = 30
_DEFAULT_EMBED_CONCURRENCY = 2
_DEFAULT_SCROLL_LIMIT = 2048

logger = logging.getLogger("import_sdltm_incremental")


@dataclass(frozen=True)
class Candidate:
    source: str
    target: str
    status: str
    source_file: str
    source_lang: str = "zh"
    target_lang: str = "en"


@dataclass(frozen=True)
class ExistingPoint:
    point_id: Any
    status: str | None
    context: str | None = None
    metadata: dict | None = None
    protected: bool = False
    replaces: tuple[str | int, ...] = ()

    def same_sense(self, other: ExistingPoint) -> bool:
        return self.context == other.context and self.metadata == other.metadata


@dataclass
class ImportPlan:
    to_embed: list[Candidate]
    to_clone: list[tuple[Candidate, Any, list[Any]]]
    skipped_existing: int
    skipped_protected: int = 0
    to_retire: list[str | int] = field(default_factory=list)

    @property
    def embedding_sources(self) -> set[str]:
        return {c.source for c in self.to_embed}


def status_for_path(path: str | Path, default_status: str | None = None) -> str:
    """Map an SDLTM library file/name to the RAG quality status."""
    name = Path(path).name.lower()
    if "designer" in name:
        return "Designer Reviewed"
    if "cqa" in name:
        return "CQA_Done"
    if "lqa" in name:
        return "Done_LQA edited"
    if "gt" in name or "st" in name:
        return "Done"
    if default_status:
        if default_status not in STATUS_RANK:
            raise ValueError(f"不支持的默认 TM 分级: {default_status}; allowed={list(STATUS_RANK)}")
        return default_status
    raise ValueError(f"无法从文件名判断 TM 分级: {path}")


def status_rank(status: str | None) -> int:
    return STATUS_RANK.get((status or "").strip(), 99)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def extract_segment_text(segment_xml: str, *, expected_lang: str | None = None) -> str:
    """Extract visible segment text from SDLTM XML.

    SDLTM stores segment text and inline tag metadata in the same XML. Only
    ``Text`` element values are user-visible translation content; tag metadata
    such as Anchor/TagID must not enter RAG text.
    """
    try:
        root = ET.fromstring(segment_xml)
    except ET.ParseError as exc:
        raise ValueError(f"SDLTM segment XML 解析失败: {exc}") from exc

    if expected_lang:
        for elem in root:
            if _local_name(elem.tag) != "CultureName" or not elem.text:
                continue
            primary = elem.text.strip().lower().replace("_", "-").split("-")[0]
            if primary and primary != expected_lang:
                raise ValueError("SDLTM 文件内声明的语言与选择的语言对不一致")
    parts: list[str] = []
    for elem in root.iter():
        if _local_name(elem.tag) != "Text":
            continue
        value_children = [c for c in list(elem) if _local_name(c.tag) == "Value"]
        if value_children:
            parts.extend("".join(v.itertext()) for v in value_children)
        else:
            parts.append("".join(elem.itertext()))
    return "".join(parts).strip()


def point_id_for(candidate: Candidate) -> str:
    from app.schemas.rag import CorpusEntry
    from app.services.rag_service import corpus_identity, corpus_point_id

    entry = CorpusEntry(source=candidate.source, target=candidate.target, status=candidate.status)
    return corpus_point_id(corpus_identity(entry, candidate.source_lang, candidate.target_lang))


def best_candidate_by_pair(
    candidates: Iterable[Candidate],
) -> tuple[dict[tuple[str, str], Candidate], int]:
    """Deduplicate incoming TM by pair and keep the highest quality status."""
    selected: dict[tuple[str, str], Candidate] = {}
    skipped = 0
    language_pair = None
    for candidate in candidates:
        pair = (candidate.source_lang, candidate.target_lang)
        if language_pair is None:
            language_pair = pair
        elif language_pair != pair:
            raise ValueError("一次 SDLTM 导入只能处理一个语言对")
        key = candidate.source.strip(), candidate.target.strip()
        if not all(key):
            skipped += 1
            continue
        current = selected.get(key)
        if current is not None:
            skipped += 1
            if status_rank(candidate.status) >= status_rank(current.status):
                continue
        selected[key] = (
            candidate if key == (candidate.source, candidate.target)
            else replace(candidate, source=key[0], target=key[1])
        )
    return selected, skipped


def plan_incremental_import(
    candidates_by_pair: dict[tuple[str, str], Candidate],
    existing_by_pair: dict[tuple[str, str], list[ExistingPoint]],
) -> ImportPlan:
    """Plan import actions without requiring new embeddings for existing pairs."""
    plan = ImportPlan(to_embed=[], to_clone=[], skipped_existing=0)
    for key, candidate in candidates_by_pair.items():
        points = existing_by_pair.get(key, [])
        if not points:
            plan.to_embed.append(candidate)
            continue
        if any(point.protected for point in points):
            # SDLTM cannot decide whether a document has been re-enabled.
            plan.skipped_protected += 1
            continue

        best = min(points, key=lambda p: status_rank(p.status))
        if status_rank(best.status) <= status_rank(candidate.status):
            plan.skipped_existing += 1
            # The replacement may have been confirmed just before a crash.
            # Only finish a retirement for this exact pair, sense and upgrade.
            for current in points:
                if (not current.replaces or current.status != candidate.status
                        or current.point_id != point_id_for(candidate)):
                    continue
                plan.to_retire.extend(
                    point.point_id for point in points
                    if point.point_id in current.replaces and point.same_sense(current)
                    and status_rank(point.status) > status_rank(current.status)
                )
            continue
        obsolete = [point.point_id for point in points if point.same_sense(best)]
        plan.to_clone.append((candidate, best.point_id, obsolete))
    return plan


def iter_sdltm_candidates(
    path: Path, default_status: str | None = None, *, source_lang: str = "zh", target_lang: str = "en",
) -> Iterable[Candidate]:
    status = status_for_path(path, default_status=default_status)
    uri = path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            select source_segment, target_segment
            from translation_units
            where source_segment is not null
              and trim(source_segment) <> ''
              and target_segment is not null
              and trim(target_segment) <> ''
            """
        )
        for row in rows:
            source = extract_segment_text(row["source_segment"], expected_lang=source_lang)
            target = extract_segment_text(row["target_segment"], expected_lang=target_lang)
            if source and target:
                yield Candidate(source, target, status, path.name, source_lang, target_lang)


def load_candidates(
    tm_dir: Path,
    limit: int = 0,
    default_status: str | None = None,
    *,
    source_lang: str = "zh",
    target_lang: str = "en",
) -> tuple[list[Candidate], dict[str, int]]:
    paths = sorted(tm_dir.glob("*.sdltm"))
    if not paths:
        raise SystemExit(f"未找到 SDLTM 文件: {tm_dir}")

    candidates: list[Candidate] = []
    counts: dict[str, int] = {}
    for path in paths:
        count = 0
        for candidate in iter_sdltm_candidates(
            path, default_status=default_status, source_lang=source_lang, target_lang=target_lang,
        ):
            candidates.append(candidate)
            count += 1
            if limit and len(candidates) >= limit:
                counts[path.name] = count
                return candidates, counts
        counts[path.name] = count
    return candidates, counts


async def scan_existing_pairs(client: Any, collection: str, limit: int, source_lang: str, target_lang: str) -> dict[tuple[str, str], list[ExistingPoint]]:
    from app.services.rag_service import _language_filter, scroll_pages

    existing: dict[tuple[str, str], list[ExistingPoint]] = defaultdict(list)
    scanned = 0
    async for points in scroll_pages(
        client, collection, limit=limit, scroll_filter=_language_filter(source_lang, target_lang),
        with_payload=["source", "target", "status", "context", "metadata", "disabled", "sdltm_replaces"],
        with_vectors=False,
    ):
        for point in points:
            payload = point.payload or {}
            source, target = payload.get("source"), payload.get("target")
            if not isinstance(source, str) or not isinstance(target, str) or not source.strip() or not target.strip():
                continue
            metadata = payload.get("metadata") or {}
            status = payload.get("status")
            protected = (
                bool(payload.get("disabled")) or not isinstance(metadata, dict)
                or metadata.get("kind") == "knowledge_chunk" or bool(metadata.get("file_id"))
                or bool(metadata.get("disabled"))
            )
            replaces = payload.get("sdltm_replaces")
            existing[source.strip(), target.strip()].append(ExistingPoint(
                point.id, status if isinstance(status, str) else None,
                context=payload.get("context"), metadata=metadata or None,
                protected=protected, replaces=tuple(replaces) if isinstance(replaces, list) else (),
            ))
        scanned += len(points)
        if scanned and scanned % (limit * 10) == 0:
            logger.info("已扫描 Qdrant payload: %d", scanned)
    logger.info("Qdrant payload 扫描完成: points=%d unique_pairs=%d", scanned, len(existing))
    return dict(existing)


def _summary_dict(
    *,
    candidates_total: int,
    incoming_unique: int,
    incoming_duplicates_skipped: int,
    per_file_counts: dict[str, int],
    plan: ImportPlan,
    collection: str,
    dry_run: bool,
) -> dict[str, Any]:
    return {
        "collection": collection,
        "dry_run": dry_run,
        "candidates_total": candidates_total,
        "incoming_unique_pairs": incoming_unique,
        "incoming_duplicates_skipped": incoming_duplicates_skipped,
        "skipped_existing_better_or_equal": plan.skipped_existing,
        "skipped_protected": plan.skipped_protected,
        "pending_retirements": len(plan.to_retire),
        "new_pairs_need_embedding": len(plan.to_embed),
        "unique_sources_need_embedding": len(plan.embedding_sources),
        "pairs_upgraded_by_vector_reuse": len(plan.to_clone),
        "per_file_counts": per_file_counts,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _iter_batches(items: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _point_payload(candidate: Candidate) -> dict[str, Any]:
    return {
        "source": candidate.source,
        "source_lang": candidate.source_lang,
        "target_lang": candidate.target_lang,
        "target": candidate.target,
        "status": candidate.status,
        "priority_rank": status_rank(candidate.status),
        "source_tm": candidate.source_file,
    }


async def _retire_points(client: Any, collection: str, obsolete: list[Any]) -> None:
    from qdrant_client import models

    from app.services.rag_service import require_completed

    for chunk in _iter_batches(list(dict.fromkeys(obsolete)), 128):
        result = await client.delete(
            collection_name=collection, points_selector=models.PointIdsList(points=chunk), wait=True,
        )
        require_completed(result)


async def _upsert_clone_upgrades(client: Any, collection: str, clone_actions: list[tuple[Candidate, Any, list[Any]]]) -> int:
    if not clone_actions:
        return 0

    from qdrant_client import models

    from app.services.rag_service import (
        _VEC_DENSE,
        _VEC_SPARSE,
        _to_sparse,
        require_completed,
    )

    upgraded = 0
    for chunk in _iter_batches(clone_actions, 128):
        reuse_ids = [reuse_id for _, reuse_id, _ in chunk]
        records = await client.retrieve(
            collection_name=collection,
            ids=reuse_ids,
            with_vectors=True,
            with_payload=["context", "metadata"],
        )
        by_id = {record.id: record for record in records}
        points = []
        delete_ids: list[Any] = []
        for candidate, reuse_id, obsolete_ids in chunk:
            record = by_id.get(reuse_id)
            vector = getattr(record, "vector", None)
            if not isinstance(vector, dict) or _VEC_DENSE not in vector:
                raise RuntimeError(f"无法复用 existing vector: point_id={reuse_id}")
            new_id = point_id_for(candidate)
            prior = getattr(record, "payload", None) or {}
            payload = _point_payload(candidate)
            for name in ("context", "metadata"):
                if name in prior:
                    payload[name] = prior[name]
            # Persist the exact superseded IDs with the replacement, so a
            # restart never needs to infer which lower-ranked rows to retire.
            payload["sdltm_replaces"] = [key for key in obsolete_ids if key != new_id]
            points.append(
                models.PointStruct(
                    id=new_id,
                    vector={
                        _VEC_DENSE: vector[_VEC_DENSE],
                        _VEC_SPARSE: _to_sparse(candidate.source),
                    },
                    payload=payload,
                )
            )
            delete_ids.extend(obsolete_ids)
        result = await client.upsert(collection_name=collection, points=points, wait=True)
        require_completed(result)
        retained = {point.id for point in points}
        await _retire_points(client, collection, [key for key in delete_ids if key not in retained])
        upgraded += len(points)
        logger.info("复用向量升级完成: %d/%d", upgraded, len(clone_actions))
    return upgraded


async def _embed_and_upsert_new(
    client: Any,
    collection: str,
    candidates: list[Candidate],
    batch_size: int,
    concurrency: int,
    progress_path: Path,
    summary: dict[str, Any],
) -> int:
    if not candidates:
        return 0

    from qdrant_client import models

    from app.dependencies import get_llm_service
    from app.services.rag_service import (
        _VEC_DENSE,
        _VEC_SPARSE,
        _to_sparse,
        gather_or_cancel,
        require_completed,
    )

    if min(batch_size, concurrency) <= 0:
        raise ValueError("batch size and concurrency must be positive")
    llm_svc = get_llm_service()
    source_to_candidates: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        source_to_candidates[candidate.source].append(candidate)
    sources = list(source_to_candidates)
    chunks = _iter_batches(sources, batch_size)
    total_batches = (len(sources) + batch_size - 1) // batch_size
    inserted = 0

    async def worker() -> None:
        nonlocal inserted
        for chunk in chunks:
            vectors = await llm_svc.embed_batch(chunk)
            points = [
                models.PointStruct(
                    id=point_id_for(candidate),
                    vector={_VEC_DENSE: vector, _VEC_SPARSE: _to_sparse(source)},
                    payload=_point_payload(candidate),
                )
                for source, vector in zip(chunk, vectors, strict=True)
                for candidate in source_to_candidates[source]
            ]
            result = await client.upsert(collection_name=collection, points=points, wait=True)
            require_completed(result)
            # No await between incrementing the counter and saving the summary.
            inserted += len(points)
            summary["inserted_new_pairs"] = inserted
            summary["embedding_batches_completed"] = summary.get("embedding_batches_completed", 0) + 1
            summary["embedding_batches_total"] = total_batches
            summary["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            _save_json(progress_path, summary)
            logger.info(
                "新增 embedding 入库进度: pairs=%d/%d batches=%d/%d",
                inserted,
                len(candidates),
                summary["embedding_batches_completed"],
                total_batches,
            )

    try:
        await gather_or_cancel(worker() for _ in range(min(concurrency, total_batches)))
        return inserted
    finally:
        await llm_svc.aclose()


async def _ensure_collection_for_import(client: Any, collection: str, settings: Any, *, commit: bool) -> bool:
    from qdrant_client import models
    from qdrant_client.http.exceptions import UnexpectedResponse

    from app.services.llm_service import LLMService
    from app.services.rag_service import _VEC_DENSE, _VEC_SPARSE

    try:
        await client.get_collection(collection)
        return True
    except UnexpectedResponse as exc:
        if exc.status_code != 404:
            raise
    except ValueError as exc:
        # Qdrant local mode reports missing collections via ValueError.
        if not str(exc).startswith("missing:") and "not found" not in str(exc).lower():
            raise
    if not commit:
        return False

    llm_svc = LLMService(settings)
    try:
        probe = await llm_svc.embed("probe")
    finally:
        if hasattr(llm_svc, "aclose"):
            await llm_svc.aclose()
    vector_size = len(probe)
    await client.create_collection(
        collection_name=collection,
        vectors_config={
            _VEC_DENSE: models.VectorParams(
                size=vector_size,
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
    logger.info("collection 已创建: %s dim=%d", collection, vector_size)
    return True


async def run(args: argparse.Namespace) -> dict[str, Any]:
    from qdrant_client import AsyncQdrantClient

    from app.config import get_settings
    from app.services.languages import resolve_optional_language_pair
    from app.utils.progress_tracker import CorpusRevisions

    if min(args.batch_size, args.embedding_concurrency, args.scroll_limit) <= 0 or args.limit < 0:
        raise ValueError("batch size, concurrency, scroll limit must be positive and limit nonnegative")
    progress_paths = (args.progress.resolve(), args.progress.with_suffix(args.progress.suffix + ".tmp").resolve())
    if any(path.resolve() in progress_paths for path in args.tm_dir.glob("*.sdltm")):
        raise ValueError("--progress 及其临时文件不能覆盖语料文件")
    settings = get_settings()
    revisions = CorpusRevisions(getattr(settings, "progress_dir", args.progress.parent))
    source_lang, target_lang = resolve_optional_language_pair(args.source_lang, args.target_lang)
    if not source_lang or not target_lang:
        raise ValueError("SDLTM 需要明确的语言对")
    collection = args.collection or settings.qdrant_collection
    candidates, per_file_counts = load_candidates(
        args.tm_dir,
        limit=args.limit,
        default_status=args.default_status, source_lang=source_lang, target_lang=target_lang,
    )
    selected, incoming_duplicates = best_candidate_by_pair(candidates)

    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=60.0)
    try:
        expected = revisions.snapshot((collection,)).get(collection, "") if args.commit else None
        collection_exists = await _ensure_collection_for_import(client, collection, settings, commit=False)
        existing = await scan_existing_pairs(client, collection, args.scroll_limit, source_lang, target_lang) if collection_exists else {}
        plan = plan_incremental_import(selected, existing)
        summary = _summary_dict(
            candidates_total=len(candidates),
            incoming_unique=len(selected),
            incoming_duplicates_skipped=incoming_duplicates,
            per_file_counts=per_file_counts,
            plan=plan,
            collection=collection,
            dry_run=not args.commit,
        )
        _save_json(args.progress, summary)
        logger.info("导入计划: %s", json.dumps(summary, ensure_ascii=False))

        if not args.commit:
            return summary

        summary["upgraded_by_vector_reuse"] = 0
        inserted = 0
        if not collection_exists or plan.to_clone or plan.to_embed or plan.to_retire:
            # Do not publish a plan computed against a collection that has since changed.
            with revisions.writing(collection, expected=expected):
                if not collection_exists:
                    await _ensure_collection_for_import(client, collection, settings, commit=True)
                if plan.to_retire:
                    await _retire_points(client, collection, plan.to_retire)
                    summary["pending_retirements"] = 0
                summary["upgraded_by_vector_reuse"] = await _upsert_clone_upgrades(client, collection, plan.to_clone)
                _save_json(args.progress, summary)
                inserted = await _embed_and_upsert_new(
                    client=client,
                    collection=collection,
                    candidates=plan.to_embed,
                    batch_size=args.batch_size,
                    concurrency=args.embedding_concurrency,
                    progress_path=args.progress,
                    summary=summary,
                )
        summary["inserted_new_pairs"] = inserted
        summary["dry_run"] = False
        summary["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        _save_json(args.progress, summary)
        return summary
    finally:
        await client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Incrementally import SDLTM TM files into Qdrant RAG.")
    parser.add_argument("tm_dir", type=Path, help="Directory containing .sdltm files")
    parser.add_argument("--source-lang", default="zh")
    parser.add_argument("--target-lang", default="en")
    parser.add_argument("--collection", default=None, help="Target Qdrant collection; default uses .env")
    parser.add_argument("--progress", type=Path, default=_DEFAULT_PROGRESS, help="Progress/summary JSON path")
    parser.add_argument("--limit", type=int, default=0, help="Only process first N candidates for testing")
    parser.add_argument(
        "--default-status",
        choices=sorted(STATUS_RANK),
        default=None,
        help="Fallback quality status for SDLTM files whose names do not encode Designer/CQA/LQA/GT/ST.",
    )
    parser.add_argument("--scroll-limit", type=int, default=_DEFAULT_SCROLL_LIMIT, help="Qdrant scroll page size")
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE, help="Unique source texts per embedding batch")
    parser.add_argument(
        "--embedding-concurrency",
        type=int,
        default=_DEFAULT_EMBED_CONCURRENCY,
        help="Concurrent embedding batches",
    )
    parser.add_argument("--commit", action="store_true", help="Actually write to Qdrant and call embedding API")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args()
    summary = asyncio.run(run(args))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
