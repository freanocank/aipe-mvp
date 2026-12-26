from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from contextlib import ExitStack

from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.services.project_service import get_project_registry
from app.services.rag_library_service import get_rag_library_registry
from app.services.rag_service import require_completed, scroll_pages
from app.utils.progress_tracker import CorpusRevisions


async def migrate(*, apply: bool) -> int:
    settings = get_settings()
    bindings: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    libraries = {item.id: item for item in get_rag_library_registry().list()}
    ambiguous = {
        item.collection for item in libraries.values() if not item.owner_project_id
    }
    ambiguous.update(
        filter(
            None,
            (
                settings.rag_global_collection,
                settings.rag_special_collection,
                settings.rag_game_kb_collection,
                settings.rag_l10n_kb_collection,
            ),
        )
    )
    for project_id, profile in get_project_registry().list():
        if profile.qdrant_collection:
            bindings[profile.qdrant_collection].append(
                (project_id, profile.source_lang, profile.target_lang)
            )
            if len(profile.target_langs) != 1:
                ambiguous.add(profile.qdrant_collection)
        for library_id in profile.rag_library_ids or ():
            library = libraries.get(library_id)
            if library and library.owner_project_id != project_id:
                ambiguous.add(library.collection)
        if profile.reference_qdrant_collection:
            ambiguous.add(profile.reference_qdrant_collection)

    revisions = CorpusRevisions(settings.progress_dir)
    client = AsyncQdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        timeout=30.0,
    )
    changed = 0
    try:
        for collection, projects in sorted(bindings.items()):
            if len(projects) != 1 or collection in ambiguous:
                names = ", ".join(project_id for project_id, _, _ in projects)
                print(
                    f"SKIP {collection}: shared or ambiguous bindings [{names}]; re-upload required"
                )
                continue
            project_id, source_lang, target_lang = projects[0]
            if not await client.collection_exists(collection):
                print(f"SKIP {collection}: collection absent")
                continue
            expected = revisions.snapshot((collection,)).get(collection, "") if apply else None
            collection_changed = 0
            # A no-op migration must not invalidate any translations. Acquire the
            # writer only on first mutation and recheck the version read before scanning.
            with ExitStack() as stack:
                async for points in scroll_pages(client, collection, limit=256, with_payload=True, with_vectors=False):
                    missing = [
                        point.id for point in points
                        if not (point.payload or {}).get("source_lang")
                        and not (point.payload or {}).get("target_lang")
                    ]
                    if apply and missing:
                        if not collection_changed:
                            stack.enter_context(revisions.writing(collection, expected=expected))
                        result = await client.set_payload(
                            collection_name=collection,
                            payload={"source_lang": source_lang, "target_lang": target_lang},
                            points=missing, wait=True,
                        )
                        require_completed(result)
                    collection_changed += len(missing)
            changed += collection_changed
            action = "UPDATED" if apply else "WOULD_UPDATE"
            print(
                f"{action} {collection}: {collection_changed} points -> "
                f"{source_lang}-{target_lang} ({project_id})"
            )
    finally:
        await client.close()
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tag legacy single-project RAG points with their default language pair."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write payload changes. Without this flag the command is a dry run.",
    )
    args = parser.parse_args()
    changed = asyncio.run(migrate(apply=args.apply))
    print(f"TOTAL {'updated' if args.apply else 'would update'}: {changed}")


if __name__ == "__main__":
    main()
