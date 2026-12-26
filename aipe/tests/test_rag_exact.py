from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.config import get_settings
from app.services.rag_service import RAGService


class _NoEmbedLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        raise AssertionError(f"exact lookup must not embed: {text}")


class _FakeExactClient:
    def __init__(
        self,
        pages: dict[object, tuple[list[SimpleNamespace], object]],
        *,
        source_indexed: bool = True,
    ) -> None:
        self.pages = pages
        self.source_indexed = source_indexed
        self.scroll_calls: list[dict] = []
        self.payload_index_calls: list[dict] = []

    async def get_collection(self, collection_name: str):
        schema = {"source": object()} if self.source_indexed else {}
        return SimpleNamespace(payload_schema=schema)

    async def create_payload_index(self, **kwargs):
        self.payload_index_calls.append(kwargs)
        self.source_indexed = True

    async def scroll(self, **kwargs):
        self.scroll_calls.append(kwargs)
        return self.pages[kwargs.get("offset")]


class _ClientBackedRAGService(RAGService):
    def __init__(self, client: _FakeExactClient, llm: _NoEmbedLLM) -> None:
        settings = get_settings().model_copy(update={"qdrant_collection": "exact_test"})
        super().__init__(settings, llm)  # type: ignore[arg-type]
        self.fake_client = client

    @property
    def _client(self):
        return self.fake_client


class _ReadOnlySearchClient:
    def __init__(self) -> None:
        self.payload_index_calls: list[dict] = []

    async def get_collection(self, collection_name: str):
        params = SimpleNamespace(
            vectors={"dense": SimpleNamespace(size=1)},
            sparse_vectors={"sparse": object()},
        )
        return SimpleNamespace(
            config=SimpleNamespace(params=params),
            payload_schema={},
        )

    async def create_payload_index(self, **kwargs):
        self.payload_index_calls.append(kwargs)
        raise PermissionError("read-only Qdrant credentials")

    async def query_points(self, **kwargs):
        return SimpleNamespace(points=[])


class _SearchLLM:
    async def embed(self, text: str) -> list[float]:
        return [1.0]


def _point(source: str, target: str, status: str) -> SimpleNamespace:
    return SimpleNamespace(payload={"source": source, "target": target, "status": status})


def test_exact_lookup_pages_before_selecting_highest_priority_match():
    first_page = [_point("同源", f"Done {i}", "Done") for i in range(5)]
    second_page = [_point("同源", "Designer target", "Designer Reviewed")]
    client = _FakeExactClient(
        {
            None: (first_page, "page-2"),
            "page-2": (second_page, None),
        }
    )
    llm = _NoEmbedLLM()
    svc = _ClientBackedRAGService(client, llm)

    hits = asyncio.run(svc.find_exact_source_matches("同源", top_k=1))

    assert [(hit.target, hit.status) for hit in hits] == [
        ("Designer target", "Designer Reviewed")
    ]
    assert len(client.scroll_calls) == 2
    assert llm.calls == 0


def test_exact_lookup_batches_multiple_sources_into_one_scroll_sequence():
    client = _FakeExactClient(
        {
            None: (
                [
                    _point("源一", "Target one", "Done"),
                    _point("源二", "Target two", "Designer Reviewed"),
                ],
                None,
            )
        }
    )
    llm = _NoEmbedLLM()
    svc = _ClientBackedRAGService(client, llm)
    find_many = getattr(svc, "find_exact_source_matches_many", None)

    assert callable(find_many)
    matches = asyncio.run(find_many(["源一", "源二", "源一"], top_k=1))

    assert matches["源一"][0].target == "Target one"
    assert matches["源二"][0].target == "Target two"
    assert len(client.scroll_calls) == 1
    condition = client.scroll_calls[0]["scroll_filter"].must[0]
    assert set(condition.match.any) == {"源一", "源二"}
    assert llm.calls == 0


def test_exact_lookup_lazily_creates_source_payload_index():
    client = _FakeExactClient({None: ([], None)}, source_indexed=False)
    svc = _ClientBackedRAGService(client, _NoEmbedLLM())

    assert asyncio.run(svc.find_exact_source_matches("源文")) == []

    assert {call["field_name"] for call in client.payload_index_calls} == {"source", "source_lang", "target_lang"}
    assert client.payload_index_calls[0]["field_name"] == "source"
    assert client.payload_index_calls[0]["wait"] is True


def test_regular_search_does_not_require_payload_index_write_access():
    client = _ReadOnlySearchClient()
    settings = get_settings().model_copy(update={"qdrant_collection": "readonly_test"})

    class _ReadOnlyClientService(RAGService):
        @property
        def _client(self):
            return client

    svc = _ReadOnlyClientService(settings, _SearchLLM())  # type: ignore[arg-type]

    assert asyncio.run(svc.search("query")) == []
    assert client.payload_index_calls == []


def test_exact_lookup_skips_malformed_and_disabled_payloads_but_keeps_context():
    rows = [
        {"source": "灯", "target": value}
        for value in (None, True, " ", 4, ["bad"], {"en": "bad"})
    ]
    rows.extend([
        {"source": "灯", "target": "Outdated", "disabled": True},
        {"source": "灯", "target": "Light", "context": "技能"},
    ])
    client = _FakeExactClient({None: ([SimpleNamespace(payload=p) for p in rows], None)})
    svc = _ClientBackedRAGService(client, _NoEmbedLLM())
    hits = asyncio.run(svc.find_exact_source_matches("灯", top_k=20))
    assert [(hit.target, hit.context) for hit in hits] == [("Light", "技能")]


def test_exact_lookup_has_a_per_library_deadline():
    import pytest

    from app.errors import TranslationError

    class SlowLibrary(_FakeExactClient):
        async def scroll(self, **kwargs):
            if kwargs["collection_name"] == "slow":
                await asyncio.sleep(0.15)
            return await super().scroll(**kwargs)

    async def run():
        client = SlowLibrary({None: ([_point("甲", "A", "Done")], None)})
        svc = _ClientBackedRAGService(client, _NoEmbedLLM())
        svc.settings = svc.settings.model_copy(update={"rag_search_timeout": 0.02})
        with pytest.raises(TranslationError, match="超时"):
            await svc.find_exact_source_matches("甲", collection="slow")
        with pytest.raises(TranslationError, match="暂时不可用"):
            await svc.find_exact_source_matches("甲", collection="slow")
        assert (await svc.find_exact_source_matches("甲", collection="healthy"))[0].target == "A"

    asyncio.run(run())


def test_readonly_exact_lookup_can_scroll_without_payload_index_permissions():
    class ReadOnly(_FakeExactClient):
        async def create_payload_index(self, **kwargs):
            raise PermissionError("no writes")

    svc = _ClientBackedRAGService(ReadOnly({None: ([_point("甲", "A", "Done")], None)}), _NoEmbedLLM())
    assert asyncio.run(svc.find_exact_source_matches("甲"))[0].target == "A"


def test_repeated_page_token_is_rejected_even_for_multi_page_cycles():
    import pytest

    from app.errors import TranslationError
    class Cycle(_FakeExactClient):
        async def scroll(self, **kwargs):
            self.scroll_calls.append(kwargs)
            if len(self.scroll_calls) > 3:
                raise AssertionError("cursor reused")
            return [], [7, 8, 7][len(self.scroll_calls) - 1]

    async def run():
        for operation in ["exact", "knowledge"]:
            svc = _ClientBackedRAGService(Cycle({}), _NoEmbedLLM())
            with pytest.raises(TranslationError):
                if operation == "exact":
                    await svc.find_exact_source_matches("月")
                else:
                    await svc.read_knowledge_file_points("docs", file_id="manual")

    asyncio.run(run())
