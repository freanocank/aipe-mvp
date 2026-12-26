import asyncio
from types import SimpleNamespace
from typing import ClassVar

import pytest

from scripts.import_sdltm_incremental import (
    Candidate,
    ExistingPoint,
    best_candidate_by_pair,
    extract_segment_text,
    plan_incremental_import,
    status_for_path,
)


def test_status_for_path_maps_tm_tiers():
    assert status_for_path("Designer库0629.sdltm") == "Designer Reviewed"
    assert status_for_path("CQA库0629.sdltm") == "CQA_Done"
    assert status_for_path("LQA库0629.sdltm") == "Done_LQA edited"
    assert status_for_path("GT库0629.sdltm") == "Done"
    assert status_for_path("ST库0629.sdltm") == "Done"


def test_status_for_path_accepts_explicit_default_for_unclassified_tm():
    assert status_for_path("Isekai_EN-DE_TM_20260702.sdltm", default_status="Done") == "Done"


def test_status_for_path_still_rejects_unclassified_tm_without_default():
    try:
        status_for_path("Isekai_EN-DE_TM_20260702.sdltm")
    except ValueError as exc:
        assert "无法从文件名判断 TM 分级" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_extract_segment_text_uses_text_values_and_ignores_tag_metadata():
    xml = """
    <Segment>
      <Elements>
        <Text><Value>问</Value></Text>
        <Tag>
          <Type>Start</Type>
          <Anchor>7</Anchor>
          <TagID>not visible</TagID>
        </Tag>
        <Text><Value>剑</Value></Text>
      </Elements>
      <CultureName>zh-CN</CultureName>
    </Segment>
    """

    assert extract_segment_text(xml) == "问剑"


def test_best_candidate_by_pair_keeps_highest_quality_status():
    candidates = [
        Candidate("同源", "Same target", "Done", "GT库0629.sdltm"),
        Candidate("同源", "Same target", "Designer Reviewed", "Designer库0629.sdltm"),
        Candidate("另一条", "Another", "CQA_Done", "CQA库0629.sdltm"),
    ]

    selected, skipped = best_candidate_by_pair(candidates)

    assert selected[("同源", "Same target")].status == "Designer Reviewed"
    assert selected[("另一条", "Another")].status == "CQA_Done"
    assert skipped == 1


def test_plan_incremental_import_skips_existing_and_reuses_vectors_for_upgrades():
    new_best = Candidate("新句", "New target", "Done", "GT库0629.sdltm")
    exact_existing = Candidate("旧句", "Old target", "CQA_Done", "CQA库0629.sdltm")
    upgrade = Candidate("升级句", "Upgrade target", "Designer Reviewed", "Designer库0629.sdltm")
    worse_than_existing = Candidate("已更好", "Better existing", "Done", "GT库0629.sdltm")

    existing = {
        ("旧句", "Old target"): [
            ExistingPoint("old-exact", "CQA_Done"),
        ],
        ("升级句", "Upgrade target"): [
            ExistingPoint("old-lqa", "Done_LQA edited"),
        ],
        ("已更好", "Better existing"): [
            ExistingPoint("old-designer", "Designer Reviewed"),
        ],
    }

    plan = plan_incremental_import(
        {
            (new_best.source, new_best.target): new_best,
            (exact_existing.source, exact_existing.target): exact_existing,
            (upgrade.source, upgrade.target): upgrade,
            (worse_than_existing.source, worse_than_existing.target): worse_than_existing,
        },
        existing,
    )

    assert plan.to_embed == [new_best]
    assert plan.to_clone == [(upgrade, "old-lqa", ["old-lqa"])]
    assert plan.skipped_existing >= 2
    assert plan.embedding_sources == {"新句"}


def test_run_creates_missing_collection_when_committing(monkeypatch, tmp_path):
    import scripts.import_sdltm_incremental as mod

    class FakeClient:
        instances: ClassVar[list] = []

        def __init__(self, *args, **kwargs):
            self.created = []
            FakeClient.instances.append(self)

        async def get_collection(self, collection_name):
            raise ValueError(f"missing: {collection_name}")

        async def create_collection(self, **kwargs):
            self.created.append(kwargs)

        async def close(self):
            pass

    class FakeLLMService:
        def __init__(self, settings):
            pass

        async def embed(self, text):
            return [0.0, 0.0, 0.0]

        async def aclose(self):
            pass

    async def fake_scan_existing_pairs(client, collection, scroll_limit, source_lang, target_lang):
        assert (source_lang, target_lang) == ("en", "de")
        return {}

    monkeypatch.setattr("qdrant_client.AsyncQdrantClient", FakeClient)
    monkeypatch.setattr("app.services.llm_service.LLMService", FakeLLMService)
    monkeypatch.setattr(
        "app.config.get_settings",
        lambda: SimpleNamespace(
            qdrant_collection="new_corpus",
            qdrant_host="localhost",
            qdrant_port=6333,
            embedding_model="fake-embed",
        ),
    )
    monkeypatch.setattr(mod, "load_candidates", lambda *args, **kwargs: ([], {}))
    monkeypatch.setattr(mod, "scan_existing_pairs", fake_scan_existing_pairs)

    args = SimpleNamespace(
        tm_dir=tmp_path,
        collection="new_corpus",
        limit=0,
        default_status=None,
        scroll_limit=10,
        source_lang="en", target_lang="de",
        progress=tmp_path / "summary.json",
        commit=True,
        batch_size=30,
        embedding_concurrency=1,
    )

    summary = asyncio.run(mod.run(args))

    assert summary["collection"] == "new_corpus"
    assert FakeClient.instances[0].created


def _options(tmp_path, **changes):
    return SimpleNamespace(**{
        "tm_dir": tmp_path, "collection": "sample", "limit": 0, "default_status": None,
        "scroll_limit": 10, "source_lang": "zh", "target_lang": "en",
        "progress": tmp_path / "summary.json", "commit": True, "batch_size": 10,
        "embedding_concurrency": 1, **changes,
    })


def _stub_import(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock

    from app.config import Settings
    from scripts import import_sdltm_incremental as mod

    client = AsyncMock()
    client.scroll.return_value = ([], None)
    client.upsert.return_value = SimpleNamespace(status="completed")
    service = AsyncMock()
    service.embed_batch.return_value = [[1.0, 0.0]]
    settings = Settings(_env_file=None, progress_dir=str(tmp_path / "progress"))
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    monkeypatch.setattr("qdrant_client.AsyncQdrantClient", lambda **kw: client)
    monkeypatch.setattr("app.dependencies.get_llm_service", lambda: service)
    monkeypatch.setattr(mod, "load_candidates", lambda *a, **kw: ([Candidate("星", "Star", "Done", "GT.sdltm")], {}))
    return client, service


def test_sqlite_import_accepts_reserved_filename_characters(tmp_path):
    import sqlite3
    from contextlib import closing

    from scripts.import_sdltm_incremental import load_candidates

    path = tmp_path / "GT#2?.sdltm"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("create table translation_units(source_segment text, target_segment text)")
        db.execute("insert into translation_units values ('<Text>星</Text>', '<Text>Star</Text>')")
    candidates, _ = load_candidates(tmp_path)
    assert candidates == [Candidate("星", "Star", "Done", path.name)]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("option", ["batch_size", "embedding_concurrency", "scroll_limit", "limit", "progress"])
def test_invalid_sdltm_options_never_touch_the_inputs_or_collection(monkeypatch, tmp_path, option):
    from scripts import import_sdltm_incremental as mod

    client, _ = _stub_import(monkeypatch, tmp_path)
    source = tmp_path / "GT.sdltm"
    source.write_bytes(b"source")
    value = source if option == "progress" else -1
    with pytest.raises(ValueError):
        asyncio.run(mod.run(_options(tmp_path, **{option: value})))
    assert source.read_bytes() == b"source"
    client.upsert.assert_not_called()


@pytest.mark.parametrize("mode", ["dry", "updated", "unchanged", "unconfirmed", "bad_vector_count", "unavailable", "cycled"])
def test_incremental_import_guards_progress_and_revision(monkeypatch, tmp_path, mode):
    from qdrant_client.http.exceptions import UnexpectedResponse

    from app.errors import TranslationError
    from app.utils.progress_tracker import CorpusRevisions
    from scripts import import_sdltm_incremental as mod

    client, service = _stub_import(monkeypatch, tmp_path)
    args = _options(tmp_path, commit=mode not in ("dry", "unavailable", "cycled"))
    existing = SimpleNamespace(id=1, payload={"source": "星", "target": "Star", "status": "Done"})
    if mode == "unavailable":
        client.get_collection.side_effect = UnexpectedResponse(503, "Unavailable", b"", {})
        with pytest.raises(UnexpectedResponse):
            asyncio.run(mod.run(args))
    elif mode == "cycled":
        client.scroll.side_effect = [([], token) for token in (1, 2, 1, None)]
        with pytest.raises(TranslationError):
            asyncio.run(mod.run(args))
    elif mode in ("unconfirmed", "bad_vector_count"):
        if mode == "unconfirmed":
            client.upsert.return_value = SimpleNamespace(status="acknowledged")
        else:
            service.embed_batch.return_value = []
        with pytest.raises((TranslationError, ValueError)):
            asyncio.run(mod.run(args))
        service.aclose.assert_awaited_once()
        assert "completed_at" not in args.progress.read_text()
    else:
        if mode == "unchanged":
            client.scroll.return_value = ([existing], None)
        result = asyncio.run(mod.run(args))
        if mode == "updated":
            assert result["inserted_new_pairs"] == 1
            client.upsert.assert_awaited_once()
        else:
            client.upsert.assert_not_called()
    versions = CorpusRevisions(tmp_path / "progress")
    assert bool(versions.snapshot(("sample",))) == (mode in ("updated", "unconfirmed", "bad_vector_count"))
    client.close.assert_awaited_once()


@pytest.mark.parametrize("mode", ["unconfirmed", "delete_pending", "same_id"])
def test_upgrade_preserves_the_live_point_until_new_write_confirmed(monkeypatch, tmp_path, mode):
    from app.errors import TranslationError
    from scripts import import_sdltm_incremental as mod

    client, _ = _stub_import(monkeypatch, tmp_path)
    candidate = Candidate("A", "B", "Designer Reviewed", "Designer.sdltm")
    previous = mod.point_id_for(candidate) if mode == "same_id" else 1
    client.retrieve.return_value = [SimpleNamespace(id=previous, vector={"dense": [0.1, 0.2]})]
    client.upsert.return_value = SimpleNamespace(status="acknowledged" if mode == "unconfirmed" else "completed")
    client.delete.return_value = SimpleNamespace(status="acknowledged" if mode == "delete_pending" else "completed")
    upgrade = mod._upsert_clone_upgrades(client, "sample", [(candidate, previous, [previous])])
    if mode == "same_id":
        assert asyncio.run(upgrade) == 1
    else:
        with pytest.raises(TranslationError):
            asyncio.run(upgrade)
    if mode != "delete_pending":
        client.delete.assert_not_called()


@pytest.mark.asyncio
async def test_sdltm_worker_failure_closes_embedder_and_waits_for_siblings(monkeypatch, tmp_path):
    from scripts import import_sdltm_incremental as mod

    client, service = _stub_import(monkeypatch, tmp_path)
    rows = [Candidate(str(i), f"x{i}", "Done", "GT.sdltm") for i in range(100)]
    pending = asyncio.Event()
    stopped = asyncio.Event()
    running = set(asyncio.all_tasks())
    peak = 0

    async def embed(texts):
        nonlocal peak
        peak = max(peak, len(asyncio.all_tasks() - running))
        if texts == ["0"]:
            await pending.wait()
            raise RuntimeError("embedding failed")
        pending.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    service.embed_batch.side_effect = embed
    try:
        with pytest.raises(RuntimeError, match="embedding failed"):
            await mod._embed_and_upsert_new(client, "sample", rows, 1, 2, tmp_path / "status.json", {})
        assert stopped.is_set() and peak <= 2
        service.aclose.assert_awaited_once()
        client.upsert.assert_not_called()
    finally:
        outstanding = asyncio.all_tasks() - running
        for task in outstanding:
            task.cancel()
        await asyncio.gather(*outstanding, return_exceptions=True)


def _write_memory(tmp_path, source, target):
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(tmp_path / "Designer.sdltm")) as db, db:
        db.execute("create table translation_units(source_segment text, target_segment text)")
        db.execute("insert into translation_units values (?, ?)", (
            f"<Segment><Text>月</Text><CultureName>{source}</CultureName></Segment>",
            f"<Segment><Text>Moon</Text><CultureName>{target}</CultureName></Segment>",
        ))


@pytest.mark.parametrize("source, target", [("en-US", "de-DE"), ("ja-JP", "en"), ("zh", "fr")])
def test_sdltm_rejects_inconsistent_embedded_languages_before_accessing_qdrant(monkeypatch, tmp_path, source, target):
    from scripts import import_sdltm_incremental as mod

    _write_memory(tmp_path, source, target)
    original = mod.load_candidates
    client, service = _stub_import(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "load_candidates", original)
    with pytest.raises(ValueError, match="语言"):
        asyncio.run(mod.run(_options(tmp_path)))
    client.get_collection.assert_not_called()
    service.embed_batch.assert_not_called()
    assert not (tmp_path / "summary.json").exists()


def test_sdltm_matching_locale_is_not_replaced_by_default_language(monkeypatch, tmp_path):
    from scripts import import_sdltm_incremental as mod

    _write_memory(tmp_path, "ja-JP", "fr_FR")
    original = mod.load_candidates
    client, _ = _stub_import(monkeypatch, tmp_path)
    monkeypatch.setattr(mod, "load_candidates", original)
    asyncio.run(mod.run(_options(tmp_path, source_lang="ja", target_lang="fr")))
    payload = client.upsert.await_args.kwargs["points"][0].payload
    assert (payload["source_lang"], payload["target_lang"]) == ("ja", "fr")


def test_sdltm_scans_preserve_internal_spacing_and_never_coerce_invalid_payloads(monkeypatch, tmp_path):
    from scripts import import_sdltm_incremental as mod

    client, _ = _stub_import(monkeypatch, tmp_path)
    client.scroll.return_value = ([
        SimpleNamespace(id=index, payload={"source": src, "target": tgt, "status": "Done"})
        for index, (src, tgt) in enumerate([("a  b", "A\nB"), ("a b", "A B"), ({"bad": 1}, "Word"), ("c", True)])
    ], None)
    scanned = asyncio.run(mod.scan_existing_pairs(client, "sample", 10, "en", "de"))
    assert set(scanned) == {("a  b", "A\nB"), ("a b", "A B")}
    assert mod.extract_segment_text("<Text> a  b\nc&#160;d </Text>") == "a  b\nc\xa0d"


@pytest.mark.parametrize("protected", [
    {"disabled": True}, {"metadata": {"file_id": "reference", "kind": "knowledge_chunk"}},
])
def test_sdltm_upgrade_cannot_replace_disabled_or_document_managed_points(monkeypatch, tmp_path, protected):
    from scripts import import_sdltm_incremental as mod

    client, service = _stub_import(monkeypatch, tmp_path)
    item = SimpleNamespace(id=1, payload={"source": "星", "target": "Star", **protected})
    client.scroll.return_value = ([item], None)
    client.retrieve.return_value = [SimpleNamespace(id=1, vector={"dense": [1.0]})]
    client.delete.return_value = SimpleNamespace(status="completed")
    summary = asyncio.run(mod.run(_options(tmp_path)))
    client.upsert.assert_not_called()
    client.delete.assert_not_called()
    service.embed_batch.assert_not_called()
    assert summary["skipped_protected"] == 1
    assert not list((tmp_path / "progress").glob(".rag/*.version"))


def test_sdltm_upgrade_keeps_context_and_distinct_senses(monkeypatch, tmp_path):
    from scripts import import_sdltm_incremental as mod

    client, _ = _stub_import(monkeypatch, tmp_path)
    old = [SimpleNamespace(id=i, vector={"dense": [1.0]}, payload={
        "source": "星", "target": "Star", "context": context, "metadata": {"chapter": 7},
    }) for i, context in enumerate(("sky", "character"), 1)]
    client.scroll.return_value = (old, None)
    client.retrieve.return_value = old
    client.delete.return_value = SimpleNamespace(status="completed")
    result = asyncio.run(mod.run(_options(tmp_path)))
    assert result["upgraded_by_vector_reuse"] == 1
    payload = client.upsert.await_args.kwargs["points"][0].payload
    assert payload["context"] == "sky" and payload["metadata"]["chapter"] == 7
    assert client.delete.await_args.kwargs["points_selector"].points == [1]


def test_single_import_never_merges_different_languages_or_confuses_outer_whitespace():
    supplied = [
        Candidate("月", "Moon", "Done", "A"),
        Candidate(" 月 ", "Moon ", "Designer Reviewed", "B"),
    ]
    selected, skipped = best_candidate_by_pair(supplied)
    assert skipped == 1 and list(selected.values()) == [Candidate("月", "Moon", "Designer Reviewed", "B")]
    with pytest.raises(ValueError, match="语言"):
        best_candidate_by_pair([*supplied, Candidate("月", "Moon", "Done", "C", "zh", "fr")])
