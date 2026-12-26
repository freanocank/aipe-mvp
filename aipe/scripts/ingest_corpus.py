"""一次性入库脚本：把 data/corpus/corpus.xlsx 全量灌入 Qdrant。

特性：
- 读取大文件后切分成 chunk，按 ``--concurrency`` 并发分发到 RAGService
- 进度落盘到 ``data/progress/corpus_ingest.json``，中断重启自动跳过已处理偏移
- 支持 ``--reset`` 删除并重建 collection
- 支持 ``--limit`` / ``--offset`` 调试小批量
- 实时打印 done/total/elapsed/eta

⚠️ 升级到 hybrid 检索（dense + BM25 + RRF）后 collection schema 已变更
   （单匿名向量 → 命名向量 dense+sparse），首次升级**必须** ``--reset`` 重灌：

用法：
    conda run -n aipe python -m scripts.ingest_corpus --reset   # 升级后首次执行
    conda run -n aipe python -m scripts.ingest_corpus
    conda run -n aipe python -m scripts.ingest_corpus --limit 1000
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path

from app.config import Settings, get_settings
from app.dependencies import get_llm_service
from app.schemas.rag import CorpusEntry
from app.services.languages import resolve_optional_language_pair
from app.services.rag_service import RAGService, corpus_identity
from app.utils.file_parser import parse_corpus_file
from app.utils.text_utils import read_strict_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ingest_corpus")


DEFAULT_CORPUS = Path("data/corpus/corpus.xlsx")
DEFAULT_PROGRESS = Path("data/progress/corpus_ingest.json")
DEFAULT_CHUNK_SIZE = 500       # 每个并发任务覆盖的语料条数（内部仍按 100/批 embed）
DEFAULT_CONCURRENCY = 4        # 同时进行的 chunk 任务数


def _read_corpus(
    path: Path, *, source_lang: str | None = None, target_lang: str | None = None,
) -> list[CorpusEntry]:
    rows = parse_corpus_file(path, source_lang=source_lang, target_lang=target_lang)
    logger.info("语料解析完成: total=%d", len(rows))
    return [CorpusEntry(**row) for row in rows]


def _load_progress(path: Path) -> dict:
    if not path.exists():
        return {"completed_offset": 0, "indexed": 0}
    try:
        state = read_strict_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取 --progress 文件: {path}") from exc
    if not isinstance(state, dict) or not {"completed_offset", "indexed"} <= state.keys():
        raise ValueError(f"--progress 文件结构无效: {path}")
    return state


def _save_progress(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


async def _run(args: argparse.Namespace) -> None:
    source_lang, target_lang = resolve_optional_language_pair(args.source_lang, args.target_lang)
    if args.chunk_size <= 0 or args.concurrency <= 0:
        raise ValueError("--chunk-size 和 --concurrency 必须大于零")
    if args.offset < 0 or args.limit < 0:
        raise ValueError("--offset 和 --limit 不能为负数")
    if args.corpus.resolve() in {args.progress.resolve(), args.progress.with_suffix(args.progress.suffix + ".tmp").resolve()}:
        raise ValueError("--progress 及其临时文件不能与 --corpus 指向同一路径")
    entries = _read_corpus(args.corpus, source_lang=source_lang, target_lang=target_lang)
    entries = entries[args.offset : args.offset + args.limit if args.limit else None]
    if not entries:
        logger.info("无可入库条目，保留现有语料库和进度")
        return

    settings = get_settings()
    svc = RAGService(settings, get_llm_service())
    try:
        await _ingest(args, entries, svc, source_lang, target_lang, settings=settings)
    finally:
        await svc.aclose()


async def _ingest(
    args: argparse.Namespace,
    entries: list[CorpusEntry],
    svc: RAGService,
    source_lang: str | None,
    target_lang: str | None,
    *,
    settings: Settings | None = None,
) -> None:
    settings = settings or svc.settings
    # A collection name alone cannot identify the destination. Do not persist
    # credentials, URLs or model gateway parameters in human-readable progress.
    destination = (
        settings.qdrant_host, settings.qdrant_port,
        settings.embedding_base_url or settings.llm_base_url,
        settings.embedding_model, settings.embedding_dimensions,
    )
    total = len(entries)
    digest = hashlib.sha256()
    for entry in entries:
        digest.update(entry.model_dump_json().encode())
    context = {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "collection": svc.collection,
        "destination_digest": hashlib.sha256(json.dumps(destination).encode()).hexdigest(),
        "corpus_digest": digest.hexdigest(),
        "total": total,
    }
    progress_path = args.progress
    state = {"completed_offset": 0, "indexed": 0} if args.reset else _load_progress(progress_path)
    start_offset = state["completed_offset"]
    if (type(start_offset) is not int or not 0 <= start_offset <= total
            or type(state["indexed"]) is not int or state["indexed"] != start_offset):
        raise ValueError("--progress 已完成条数无效")
    if start_offset:
        context["revision"] = svc.revisions.snapshot((svc.collection,)).get(svc.collection)
        if not context["revision"] or any(state.get(k) != v for k, v in context.items()):
            raise ValueError("进度与语料、语言对、目标库或向量模型不匹配，请另选 --progress")
    if start_offset == total:
        logger.info("进度文件显示已全部完成 (%d/%d)", start_offset, total)
        return
    if start_offset:
        logger.info("从断点继续: offset=%d / total=%d", start_offset, total)

    # Bind the watermark to this write session even if the next batch fails.
    with svc.revisions.writing(svc.collection, expected=context.get("revision")) as revision:
        context["revision"] = revision
        _save_progress(progress_path, {**context, "completed_offset": start_offset, "indexed": start_offset})
        if args.reset:
            logger.warning("--reset 启用：将删除并重建 collection=%s", svc.collection)
            await svc.reset_collection()
        await _index_remaining(args, entries, svc, context, start_offset)


async def _index_remaining(
    args: argparse.Namespace,
    entries: list[CorpusEntry],
    svc: RAGService,
    context: dict,
    start_offset: int,
) -> None:
    source_lang, target_lang = context["source_lang"], context["target_lang"]
    total = len(entries)
    chunk_size = args.chunk_size
    # Two parallel chunks may update the same point. Apply the last row's
    # metadata consistently without changing the file offsets used to resume.
    latest = {corpus_identity(row, source_lang, target_lang): row for row in entries}
    offsets = range(start_offset, total, chunk_size)
    pending = iter(offsets)
    completed: set[int] = set()
    watermark = start_offset
    t0 = time.monotonic()

    async def worker() -> None:
        nonlocal watermark
        for off in pending:
            chunk = [latest[corpus_identity(row, source_lang, target_lang)] for row in entries[off:off + chunk_size]]
            try:
                indexed = await svc.index(chunk, source_lang=source_lang, target_lang=target_lang)
                if indexed != len(chunk):
                    raise RuntimeError(f"入库数量不符 {indexed}/{len(chunk)}")
            except Exception as exc:
                logger.error("chunk@%d 入库失败: %s", off, type(exc).__name__)
                raise
            # Only persist a contiguous prefix. No await between the update and save.
            completed.add(off)
            if off != watermark:
                continue
            while watermark in completed:
                completed.remove(watermark)
                watermark = min(watermark + chunk_size, total)
            _save_progress(args.progress, {
                "completed_offset": watermark, "indexed": watermark, **context,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            elapsed = time.monotonic() - t0
            rate = (watermark - start_offset) / max(elapsed, 1e-6)
            logger.info(
                "进度 %d/%d (%.1f%%) | rate=%.1f/s | elapsed=%ds eta=%ds",
                watermark, total, watermark / total * 100, rate, int(elapsed),
                int((total - watermark) / max(rate, 1e-6)),
            )

    await svc._ensure_collection(svc.collection)
    tasks = [asyncio.create_task(worker()) for _ in range(min(len(offsets), args.concurrency))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    logger.info(
        "全部完成: total=%d indexed=%d elapsed=%ds",
        total,
        watermark,
        int(time.monotonic() - t0),
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="将 corpus.xlsx 灌入 Qdrant")
    p.add_argument("--source-lang", default="zh")
    p.add_argument("--target-lang", default="en")
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="语料文件路径")
    p.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS, help="进度文件路径")
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="单个并发任务覆盖条数")
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="并发 chunk 数")
    p.add_argument("--limit", type=int, default=0, help="仅入库前 N 条（调试）")
    p.add_argument("--offset", type=int, default=0, help="从第 N 条开始（调试）")
    p.add_argument("--reset", action="store_true", help="清空 collection 与进度后重新入库")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
