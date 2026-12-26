"""Index monolingual reference chunks in a local sparse-only Qdrant collection."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import AsyncQdrantClient, models

from app.config import get_settings
from app.errors import TranslationError
from app.services.rag_service import _to_sparse, require_completed
from app.utils.progress_tracker import CorpusRevisions
from app.utils.text_utils import read_strict_json

ID_NAMESPACE = uuid.UUID("9ca7a9a3-6650-41b6-b99c-7cbe8de22ad8")
VECTOR_NAME = "sparse"


class _ReferenceRow(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)
    chunk_id: str = Field(pattern=r"\S")


class _Chunk(_ReferenceRow):
    chapter_title: str
    text: str = Field(pattern=r"\S")
    sha256: str


class _Aliases(_ReferenceRow):
    sparse_search_text: str = Field(pattern=r"\S")
    chapter_number: int | None
    line_start: int
    line_end: int
    source_aliases: list[str]
    client_terms: list[dict[str, Any]]


def _read_jsonl[T: _ReferenceRow](path: Path, model: type[T]) -> dict[str, T]:
    records = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = model.model_validate(read_strict_json(line))
            except ValueError as exc:
                raise ValueError(f"{path.name} line {number} is invalid") from exc
            if record.chunk_id in records:
                raise ValueError(f"{path.name} line {number} contains a repeated chunk ID")
            records[record.chunk_id] = record
    if not records:
        raise ValueError(f"{path.name} contains no records")
    return records


async def _create(client: AsyncQdrantClient, collection: str) -> None:
    created = await client.create_collection(
        collection_name=collection,
        vectors_config={},
        sparse_vectors_config={
            VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=models.SparseIndexParams(on_disk=True),
            )
        },
        on_disk_payload=True,
    )
    if not created:
        raise TranslationError("Qdrant 未确认参考库已创建")


async def command_index(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if args.reset and not args.collection.startswith("lom_reference_"):
        raise SystemExit("refusing to reset a collection outside the lom_reference_ namespace")
    # Validate both complete files before any destructive operation, including later batches.
    chunks = _read_jsonl(args.chunks, _Chunk)
    aliases = _read_jsonl(args.alias_map, _Aliases)
    if chunks.keys() != aliases.keys():
        raise ValueError("chunk and alias-map IDs differ")
    settings = get_settings()
    with CorpusRevisions(settings.progress_dir).writing(args.collection):
        client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=60.0)
        try:
            exists = await client.collection_exists(args.collection)
            if args.reset and exists:
                if not await client.delete_collection(args.collection):
                    raise TranslationError("Qdrant 未确认参考库已删除")
                exists = False
            if not exists:
                await _create(client, args.collection)
            ids = list(aliases)
            total = len(ids)
            for start in range(0, total, args.batch_size):
                points = []
                for key in ids[start:start + args.batch_size]:
                    item = aliases[key]
                    points.append(models.PointStruct(
                        id=str(uuid.uuid5(ID_NAMESPACE, key)),
                        vector={VECTOR_NAME: _to_sparse(item.sparse_search_text)},
                        payload={
                            "entry_kind": "client_reference_corpus",
                            "source_id": "source.lom.lord_txt.v1",
                            **chunks[key].model_dump(),
                            **item.model_dump(exclude={"sparse_search_text"}),
                        },
                    ))
                result = await client.upsert(collection_name=args.collection, points=points, wait=True)
                require_completed(result)
                print(f"indexed={start + len(points)}/{total}", flush=True)
            count = await client.count(collection_name=args.collection, exact=True)
            print(json.dumps({"collection": args.collection, "expected": total, "points": count.count}, ensure_ascii=False))
            if count.count != total:
                raise SystemExit("Qdrant point count mismatch")
        finally:
            await client.close()


async def command_search(args: argparse.Namespace) -> None:
    settings = get_settings()
    client = AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port, timeout=60.0)
    try:
        response = await client.query_points(
            collection_name=args.collection,
            query=_to_sparse(args.query),
            using=VECTOR_NAME,
            limit=args.top_k,
            with_payload=True,
        )
        results = [
            {
                "score": float(point.score),
                "chunk_id": (point.payload or {}).get("chunk_id"),
                "chapter_number": (point.payload or {}).get("chapter_number"),
                "chapter_title": (point.payload or {}).get("chapter_title"),
                "line_start": (point.payload or {}).get("line_start"),
                "line_end": (point.payload or {}).get("line_end"),
                "source_aliases": (point.payload or {}).get("source_aliases"),
                "text_preview": str((point.payload or {}).get("text", ""))[:500],
            }
            for point in response.points
        ]
        print(json.dumps({"query": args.query, "results": results}, ensure_ascii=False, indent=2))
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    index = subparsers.add_parser("index")
    index.add_argument("--chunks", type=Path, required=True)
    index.add_argument("--alias-map", type=Path, required=True)
    index.add_argument("--collection", required=True)
    index.add_argument("--batch-size", type=int, default=100)
    index.add_argument("--reset", action="store_true")
    index.set_defaults(func=command_index)
    search = subparsers.add_parser("search")
    search.add_argument("--collection", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=5)
    search.set_defaults(func=command_search)
    args = parser.parse_args()
    asyncio.run(args.func(args))


if __name__ == "__main__":
    main()
