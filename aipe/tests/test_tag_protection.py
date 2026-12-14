from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import projects as projects_api
from app.schemas.translate import TranslationResult
from app.services.batch_processor import BatchProcessor
from app.services.project_service import (
    PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE,
    ProjectRegistry,
)
from app.services.style_guide_service import ContentType, StyleGuideService
from app.services.translation_pipeline import TranslationPipeline
from app.services.translation_prompts import (
    BASE_SYSTEM,
    build_dialog_messages,
    build_group_messages,
    build_single_messages,
)


class _FakePipeline:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    async def translate_single(self, source: str, **kwargs) -> TranslationResult:
        self.calls.append(("single", kwargs.get("protected_tokens")))
        return TranslationResult(source=source, translation=source, status="success")

    async def translate_group(self, sources: list[str], **kwargs) -> list[TranslationResult]:
        self.calls.append(("group", kwargs.get("protected_tokens")))
        return [TranslationResult(source=item, translation=item, status="success") for item in sources]

    async def translate_dialog(self, sources: list[str], _speakers, **kwargs) -> list[TranslationResult]:
        self.calls.append(("dialog", kwargs.get("protected_tokens")))
        return [TranslationResult(source=item, translation=item, status="success") for item in sources]


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        batch_size=10,
        max_concurrent=1,
        batch_sleep=0,
        progress_dir=Path(tempfile.mkdtemp()),
        default_project="tests/zh-en",
        cluster_enabled=False,
        cluster_pair_threshold=0.9,
        cluster_min_coverage=0.5,
        cluster_max_group_size=10,
    )


class TagPromptTests(unittest.TestCase):
    def test_all_prompt_shapes_include_ordered_tag_constraints(self) -> None:
        style = StyleGuideService()
        common = {
            "style_guide_svc": style,
            "base_system": BASE_SYSTEM,
            "target_lang": "en",
        }
        messages = [
            build_single_messages(
                "Hi {name}", [], [], ContentType.UI, protected_tokens=["{name}"], **common
            ),
            build_group_messages(
                ["A %d", "B {x}"],
                [],
                [],
                ContentType.UI,
                "",
                protected_tokens=[["%d"], ["{x}"]],
                **common,
            ),
            build_dialog_messages(
                ["A %d", "B {x}"],
                [None, None],
                [],
                [],
                ContentType.SPEECH,
                None,
                protected_tokens=[["%d"], ["{x}"]],
                **common,
            ),
        ]
        for item in messages:
            self.assertIn("强制 Tag 保护约束", item[1]["content"])

    def test_project_profile_persists_tag_defaults_separately_from_qdrant(self) -> None:
        root = Path(tempfile.mkdtemp())
        registry = ProjectRegistry(root)
        project_id, profile = registry.create(
            name="Tag project", source_lang="zh", target_lang="en", qdrant_collection="tag_test"
        )
        self.assertTrue(profile.tag_rules)
        self.assertTrue(profile.allow_web_search)
        updated = registry.update_tag_rules(project_id, [r"@@[a-z]+"])
        self.assertEqual((r"@@[a-z]+",), updated.tag_rules)
        raw = (root / project_id / "profile.json").read_text(encoding="utf-8")
        self.assertIn('"tag_rules"', raw)
        self.assertIn('"qdrant_collection": "tag_test"', raw)
        self.assertIn('"allow_web_search": true', raw)

    def test_project_profile_punctuation_conversion_is_explicit_and_persisted(self) -> None:
        root = Path(tempfile.mkdtemp())
        registry = ProjectRegistry(root)
        project_id, profile = registry.create(
            name="Punctuation project",
            source_lang="zh",
            target_lang="en",
            qdrant_collection="punctuation_test",
        )
        self.assertEqual((), profile.punctuation_conversions)
        updated = registry.update_punctuation_conversions(
            project_id,
            [PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE],
        )
        self.assertEqual((PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE,), updated.punctuation_conversions)
        raw = (root / project_id / "profile.json").read_text(encoding="utf-8")
        self.assertIn('"punctuation_conversions"', raw)

    def test_project_delete_removes_managed_resources_and_is_idempotent(self) -> None:
        root = Path(tempfile.mkdtemp())
        registry = ProjectRegistry(root)
        project_id, profile = registry.create(
            name="Managed project",
            source_lang="zh",
            target_lang="en",
            qdrant_collection="managed_collection",
            collection_managed=True,
        )
        (profile.profile_dir / "terminology.json").write_text("[]", encoding="utf-8")
        self.assertTrue(registry.get(project_id).collection_managed)
        deleted = registry.delete(project_id)
        self.assertIsNotNone(deleted)
        self.assertFalse(profile.profile_dir.exists())
        self.assertIsNone(registry.delete(project_id))

    def test_legacy_project_defaults_to_external_collection(self) -> None:
        root = Path(tempfile.mkdtemp())
        project_dir = root / "legacy"
        project_dir.mkdir(parents=True)
        (project_dir / "profile.json").write_text(
            '{"name":"Legacy","source_lang":"zh","target_lang":"en","language_pair":"ZH-EN","qdrant_collection":"legacy_collection"}',
            encoding="utf-8",
        )
        self.assertFalse(ProjectRegistry(root).get("legacy").collection_managed)

    def test_project_tag_rules_route_accepts_nested_project_id(self) -> None:
        project_id = "langlobal/zh-en"
        calls: list[tuple[str, list[str]]] = []

        class _Registry:
            def update_tag_rules(self, received_project_id: str, rules: list[str]):
                calls.append((received_project_id, rules))
                return SimpleNamespace(tag_rules=tuple(rules))

        app = FastAPI()
        app.include_router(projects_api.router)
        app.dependency_overrides[projects_api.get_project_resource_manager] = lambda: SimpleNamespace(
            registry=_Registry()
        )

        response = TestClient(app).patch(
            f"/projects/{project_id}/tag-rules",
            json={"tag_rules": [r"@@[a-z]+"]},
        )

        self.assertEqual(200, response.status_code)
        self.assertEqual([(project_id, [r"@@[a-z]+"])], calls)

    def test_project_punctuation_conversion_routes_are_project_scoped(self) -> None:
        root = Path(tempfile.mkdtemp())
        registry = ProjectRegistry(root)
        project_id, _ = registry.create(
            name="Punctuation route project",
            source_lang="zh",
            target_lang="en",
            qdrant_collection="punctuation_route_test",
        )
        app = FastAPI()
        app.include_router(projects_api.router)
        app.dependency_overrides[projects_api.get_project_resource_manager] = lambda: SimpleNamespace(
            registry=registry,
            profile=registry.get,
        )
        client = TestClient(app)

        updated = client.patch(
            f"/projects/{project_id}/punctuation-conversions",
            json={"punctuation_conversions": [PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE]},
        )
        self.assertEqual(200, updated.status_code)
        self.assertEqual(
            [PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE],
            updated.json()["punctuation_conversions"],
        )
        fetched = client.get(f"/projects/{project_id}/tag-rules")
        self.assertEqual(200, fetched.status_code)
        self.assertEqual(
            [PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE],
            fetched.json()["punctuation_conversions"],
        )

    def test_project_delete_only_removes_managed_collection(self) -> None:
        def run_case(managed: bool) -> list[str]:
            profile = SimpleNamespace(
                name="Delete project", api_managed=True,
                collection_managed=managed,
                qdrant_collection="delete_collection",
            )
            deleted_collections: list[str] = []

            class _Registry:
                def list(self):
                    return []

                def delete(self, _project_id):
                    return profile

            class _Resources:
                registry = _Registry()

                def profile(self, _project_id):
                    return profile

                def evict(self, _profile):
                    return None

            class _Rag:
                async def delete_collection(self, collection):
                    deleted_collections.append(collection)
                    return True

            app = FastAPI()
            app.include_router(projects_api.router)
            app.dependency_overrides[projects_api.get_project_resource_manager] = _Resources
            app.dependency_overrides[projects_api.get_rag_service] = _Rag
            response = TestClient(app).delete("/projects/delete-project")
            self.assertEqual(200, response.status_code)
            self.assertEqual(managed, response.json()["collection_deleted"])
            return deleted_collections

        self.assertEqual(["delete_collection"], run_case(True))
        self.assertEqual([], run_case(False))

    def test_project_delete_keeps_profile_when_qdrant_fails(self) -> None:
        profile = SimpleNamespace(
            name="Delete project", api_managed=True,
            collection_managed=True,
            qdrant_collection="delete_collection",
        )
        registry_deleted: list[str] = []

        class _Registry:
            def list(self):
                return []

            def delete(self, project_id):
                registry_deleted.append(project_id)
                return profile

        class _Resources:
            registry = _Registry()

            def profile(self, _project_id):
                return profile

            def evict(self, _profile):
                return None

        class _Rag:
            async def delete_collection(self, _collection):
                raise RuntimeError("qdrant offline")

        app = FastAPI()
        app.include_router(projects_api.router)
        app.dependency_overrides[projects_api.get_project_resource_manager] = _Resources
        app.dependency_overrides[projects_api.get_rag_service] = _Rag
        response = TestClient(app).delete("/projects/delete-project")
        self.assertEqual(502, response.status_code)
        self.assertEqual([], registry_deleted)


class TagBatchTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_dedupe_and_dispatch_keep_token_lists(self) -> None:
        pipeline = _FakePipeline()
        processor = BatchProcessor(pipeline, _settings())
        result = await processor.process(
            ["same", "same"],
            "protected-dedupe",
            protected_tokens=[["{x}"], ["{y}"]],
            enable_cluster=False,
        )
        self.assertEqual(2, len(result.results))
        self.assertEqual(
            [("single", ["{x}"]), ("single", ["{y}"])],
            pipeline.calls,
        )

    async def test_group_dialog_and_fallback_keep_token_lists(self) -> None:
        pipeline = _FakePipeline()
        processor = BatchProcessor(pipeline, _settings())
        common = {"enable_rag": False, "rag_threshold": None, "rag_top_k": None}
        await processor._run_group(["A", "B"], protected_tokens=[["{a}"], ["{b}"]], **common)
        await processor._run_dialog(
            ["A", "B"],
            protected_tokens=[["{a}"], ["{b}"]],
            speakers=[None, None],
            times=None,
            dialog_id="dialog",
            **common,
        )
        await TranslationPipeline._fallback_singles(
            pipeline,
            ["A", "B"],
            protected_tokens=[["{a}"], ["{b}"]],
            enable_rag=False,
            rag_threshold=None,
            rag_top_k=None,
        )
        self.assertEqual(("group", [["{a}"], ["{b}"]]), pipeline.calls[0])
        self.assertEqual(("dialog", [["{a}"], ["{b}"]]), pipeline.calls[1])
        self.assertEqual([("single", ["{a}"]), ("single", ["{b}"])], pipeline.calls[2:])


if __name__ == "__main__":
    unittest.main()
