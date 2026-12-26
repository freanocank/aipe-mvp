from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


def test_create_project_profile_writes_relative_assets(tmp_path):
    from scripts.create_project_profile import create_project_profile

    projects_dir = tmp_path / "projects"
    style = tmp_path / "data" / "style_guide" / "guide.md"
    terms = tmp_path / "data" / "terminology" / "terms.xlsx"
    style.parent.mkdir(parents=True)
    terms.parent.mkdir(parents=True)
    style.write_text("style", encoding="utf-8")
    terms.write_bytes(b"terms")

    profile_path = create_project_profile(
        projects_dir=projects_dir,
        project_id="game/zh-en",
        language_pair="ZH-EN",
        game="Game",
        background="Project background",
        style_guide=style,
        terminology=terms,
        qdrant_collection="game_en_corpus",
        web_search_prefix="Game CN",
        prompt_notes="Keep UI concise.",
        vision_system_prompt="vision prompt",
        allow_web_search=False,
    )

    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    assert profile_path == projects_dir / "game" / "zh-en" / "profile.json"
    assert payload["source_lang"] == "zh"
    assert payload["target_lang"] == "en"
    assert payload["style_guide"] == "../../../data/style_guide/guide.md"
    assert payload["terminology"] == "../../../data/terminology/terms.xlsx"
    assert payload["qdrant_collection"] == "game_en_corpus"
    assert payload["allow_web_search"] is False
    assert payload["prompt_notes"] == "prompt_notes.md"
    assert (profile_path.parent / "prompt_notes.md").read_text(encoding="utf-8") == "Keep UI concise."


def test_create_project_profile_rejects_existing_without_force(tmp_path):
    from scripts.create_project_profile import create_project_profile

    projects_dir = tmp_path / "projects"
    project_dir = projects_dir / "game" / "zh-en"
    project_dir.mkdir(parents=True)
    (project_dir / "profile.json").write_text("{}", encoding="utf-8")

    try:
        create_project_profile(
            projects_dir=projects_dir,
            project_id="game/zh-en",
            language_pair="ZH-EN",
            game="Game",
            background="",
            style_guide=None,
            terminology=None,
            qdrant_collection=None,
            web_search_prefix=None,
            prompt_notes=None,
            vision_system_prompt=None,
        )
    except FileExistsError:
        pass
    else:
        raise AssertionError("expected FileExistsError")


def test_create_project_profile_requires_project_id_language_pair_suffix(tmp_path):
    from scripts.create_project_profile import create_project_profile

    try:
        create_project_profile(
            projects_dir=tmp_path / "projects",
            project_id="game/en",
            language_pair="ZH-EN",
            game="Game",
            background="",
            style_guide=None,
            terminology=None,
            qdrant_collection=None,
            web_search_prefix=None,
            prompt_notes=None,
            vision_system_prompt=None,
        )
    except ValueError as exc:
        assert "project_id" in str(exc)
        assert "zh-en" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_create_project_profile_preserves_v2_context_contract(tmp_path):
    from scripts.create_project_profile import create_project_profile

    profile_path = create_project_profile(
        projects_dir=tmp_path / "projects",
        project_id="game/zh-en",
        language_pair="ZH-EN",
        game="Game",
        background="",
        style_guide=None,
        terminology=None,
        qdrant_collection=None,
        web_search_prefix=None,
        prompt_notes=None,
        vision_system_prompt=None,
        profile_contract_version=2,
        profile_status="ready_with_gaps",
        distribution="internal_only",
        authority_policy=["client", "profile_maintainer"],
        terminology_status={"state": "missing_client_asset"},
        assets={
            "entities": {
                "kind": "entity_registry",
                "path": "sources/entities.json",
                "required": True,
                "availability": "included",
            }
        },
        context_pipeline_mode="enforce",
        capabilities={
            "assets.entity_registry@1": {"required": True, "asset": "entities"}
        },
        module_context_views={
            "translation": {"capabilities": ["assets.entity_registry@1"]}
        },
        content_scope={"units": 47},
        workflow={"review": "human"},
        gaps=[{"id": "gap.terms", "status": "missing"}],
    )

    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    assert payload["profile_contract_version"] == 2
    assert payload["profile_status"] == "ready_with_gaps"
    assert payload["distribution"] == "internal_only"
    assert payload["authority_policy"] == ["client", "profile_maintainer"]
    assert payload["terminology_status"] == {"state": "missing_client_asset"}
    assert payload["context_pipeline"] == {"mode": "enforce"}
    assert payload["assets"]["entities"]["kind"] == "entity_registry"
    assert payload["capabilities"]["assets.entity_registry@1"]["asset"] == "entities"
    assert payload["module_context_views"]["translation"]["capabilities"] == [
        "assets.entity_registry@1"
    ]
    assert payload["content_scope"] == {"units": 47}
    assert payload["workflow"] == {"review": "human"}
    assert payload["gaps"] == [{"id": "gap.terms", "status": "missing"}]


def test_cleanup_commands_do_not_include_volumes_by_default():
    from scripts.cleanup_dev_stack import build_cleanup_commands

    commands = build_cleanup_commands(include_build_cache=True, include_volumes=False)
    flattened = [" ".join(cmd) for cmd in commands]

    assert any("docker compose rm -f" in cmd for cmd in flattened)
    assert any("docker image prune -f" in cmd for cmd in flattened)
    assert any("docker builder prune -f" in cmd for cmd in flattened)
    assert not any("--volumes" in cmd for cmd in flattened)


def test_cleanup_commands_require_explicit_volumes():
    from scripts.cleanup_dev_stack import build_cleanup_commands

    commands = build_cleanup_commands(include_build_cache=False, include_volumes=True)
    flattened = [" ".join(cmd) for cmd in commands]

    assert any("docker compose down --volumes --remove-orphans" in cmd for cmd in flattened)


def test_run_checks_builds_docker_command_for_selected_tests():
    from scripts.run_checks import build_docker_check_command

    cmd = build_docker_check_command(Path("/repo/aipe"), ["tests/test_project_profiles.py"])
    assert cmd[:4] == ["docker", "compose", "run", "--rm"]
    assert "/repo/aipe:/work" in cmd
    assert cmd[-2:] == ["-c", "uv sync --frozen --group dev && python -m compileall -q app scripts tests && python -m pytest -q tests/test_project_profiles.py"]


def test_batch_translate_defaults_to_project_profile_collection():
    from scripts.batch_translate_files import build_translate_params

    args = SimpleNamespace(
        batch_size=20,
        project_id="wwm/zh-en",
        rag_collection=None,
        rag_threshold=0.85,
        rag_top_k=3,
        enable_rag=True,
        enable_cluster=True,
        dialog_mode=False,
        enable_web_search=True,
        web_search_dense_threshold=0.85,
        enable_vision=False,
        use_tm_exact_match=False,
    )

    params = build_translate_params(args, task_id="task_1")

    assert params["project_id"] == "wwm/zh-en"
    assert params["task_id"] == "task_1"
    assert params["use_tm_exact_match"] == "false"
    assert "rag_collection" not in params


def test_batch_translate_allows_explicit_collection_override():
    from scripts.batch_translate_files import build_translate_params

    args = SimpleNamespace(
        batch_size=20,
        project_id="wwm/zh-en",
        rag_collection="custom_corpus",
        rag_threshold=0.85,
        rag_top_k=3,
        enable_rag=True,
        enable_cluster=True,
        dialog_mode=False,
        enable_web_search=True,
        web_search_dense_threshold=0.85,
        enable_vision=False,
        use_tm_exact_match=True,
    )

    params = build_translate_params(args, task_id="task_1")

    assert params["rag_collection"] == "custom_corpus"
    assert params["use_tm_exact_match"] == "true"


def test_batch_translate_recursive_jobs_are_unique_for_duplicate_stems(tmp_path):
    from scripts.batch_translate_files import build_file_job

    src_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    first = src_dir / "chapter_a" / "dialog.xlsx"
    second = src_dir / "chapter_b" / "dialog.xlsx"

    first_task, first_output = build_file_job(
        first,
        src_dir=src_dir,
        out_dir=out_dir,
        task_prefix="run_",
        recursive=True,
    )
    second_task, second_output = build_file_job(
        second,
        src_dir=src_dir,
        out_dir=out_dir,
        task_prefix="run_",
        recursive=True,
    )

    assert first_task != second_task
    assert first_output != second_output
    assert first_task.startswith("run_chapter_a__dialog-")
    assert second_task.startswith("run_chapter_b__dialog-")
    assert first_output == out_dir / f"{first_task}.csv"
    assert second_output == out_dir / f"{second_task}.csv"


def test_batch_translate_non_recursive_job_keeps_legacy_task_id(tmp_path):
    from scripts.batch_translate_files import build_file_job

    src_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    task_id, out_path = build_file_job(
        src_dir / "dialog.xlsx",
        src_dir=src_dir,
        out_dir=out_dir,
        task_prefix="run_",
        recursive=False,
    )

    assert task_id == "run_dialog"
    assert out_path == out_dir / "run_dialog.csv"


def test_verify_stack_builds_health_url():
    from scripts.verify_stack import build_health_url

    assert build_health_url("http://localhost:8000/") == "http://localhost:8000/api/v1/health"


def test_dockerfile_copies_scripts_for_ops():
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    assert "COPY scripts ./scripts" in dockerfile


def test_docker_server_bootstrap_accepts_strict_warnings():
    import subprocess
    import sys

    root = Path(__file__).parents[1]
    cmd = next(line for line in (root / "Dockerfile").read_text().splitlines() if line.startswith("CMD "))
    args = json.loads(cmd.removeprefix("CMD "))
    ws = args[args.index("--ws") + 1] if "--ws" in args else "auto"
    # Test in a fresh process so a cached import cannot hide a startup warning.
    subprocess.run(
        [sys.executable, "-W", "error", "-c",
         "import sys, uvicorn; uvicorn.Config(sys.argv[1], ws=sys.argv[2]).load()", args[1], ws],
        cwd=root, check=True, timeout=45,
    )


def _cli_reply(task_id="rows", **changes):
    return {
        "task_id": task_id, "total": 1, "completed": 1, "status": "completed",
        "results": [{"source": "月", "translation": "Moon", "status": "success"}],
        **changes,
    }


def test_batch_file_uses_installed_http_client_and_verifies_response_identity(tmp_path, monkeypatch):
    import httpx
    import pytest

    from scripts.batch_translate_files import translate_file

    path = tmp_path / "rows.xlsx"
    path.write_bytes(b"synthetic")
    responses = iter([
        httpx.Response(200, json=_cli_reply()),
        httpx.Response(200, json=_cli_reply("other")),
        httpx.Response(400, text="SENSITIVE_CUSTOMER_TEXT"),
    ])

    def answer(url, **kwargs):
        assert url == "http://offline.invalid/api/v1/translate/file"
        assert kwargs["files"]["file"][1].read() == b"synthetic"
        assert kwargs["data"]["task_id"] == "rows"
        return next(responses)

    monkeypatch.setattr(httpx, "post", answer)
    args = ("http://offline.invalid", path, "rows", 30, {"task_id": "rows"})
    assert translate_file(*args) == _cli_reply()
    with pytest.raises(ValueError):
        translate_file(*args)
    with pytest.raises(RuntimeError, match="400") as error:
        translate_file(*args)
    assert "SENSITIVE" not in str(error.value)


def test_cli_defaults_do_not_enable_external_search_or_erase_file_context(monkeypatch, tmp_path):
    import sys

    from scripts import batch_translate_files as cli

    (tmp_path / "rows.xlsx").write_bytes(b"dummy")
    seen = []

    def translate(base, path, task_id, timeout, params):
        seen.append(params)
        return _cli_reply(task_id)

    args = ["translate", "--src-dir", str(tmp_path), "--out-dir", str(tmp_path), "--overwrite"]
    monkeypatch.setattr(cli, "translate_file", translate)
    monkeypatch.setattr(sys, "argv", args)
    assert cli.main() == 0
    assert seen[0].get("enable_web_search", "false") == "false"
    inherited = {"dialog_mode", "enable_cluster", "web_search_dense_threshold",
                 "project_id", "batch_size", "rag_top_k", "rag_threshold"}
    assert inherited.isdisjoint(seen[0])
    monkeypatch.setattr(sys, "argv", [*args, "--enable-web-search", "--no-dialog-mode", "--no-cluster",
                                    "--web-search-dense-threshold", "0", "--project-id", "game",
                                    "--batch-size", "5", "--rag-top-k", "2", "--rag-threshold", "0"])
    assert cli.main() == 0
    assert seen[1]["enable_web_search"] == "true"
    assert seen[1]["dialog_mode"] == seen[1]["enable_cluster"] == "false"
    assert seen[1]["web_search_dense_threshold"] == seen[1]["rag_threshold"] == 0
    assert seen[1]["project_id"] == "game" and seen[1]["batch_size"] == 5 and seen[1]["rag_top_k"] == 2


def test_long_multilingual_names_produce_queryable_unique_tasks(tmp_path):
    from app.utils.progress_tracker import validate_task_id
    from scripts.batch_translate_files import build_file_job

    for recursive in (True, False):
        results = [
            build_file_job(tmp_path / ("星" * 81 + end + ".xlsx"), src_dir=tmp_path, out_dir=tmp_path,
                           task_prefix="测试-", recursive=recursive)
            for end in ("甲", "乙")
        ]
        assert len({name for name, _ in results}) == 2
        for name, dest in results:
            assert validate_task_id(name) == name
            assert dest == tmp_path / f"{name}.csv" and len(dest.name.encode()) <= 255


def test_batch_cli_does_not_publish_incomplete_error_or_malformed_responses(tmp_path):
    import pytest

    from scripts.batch_translate_files import write_csv

    path = tmp_path / "rows.csv"
    for reply in (
        _cli_reply(completed=0), _cli_reply(total=2), _cli_reply(results=[]),
        _cli_reply(status="running"),
        _cli_reply(results=[{"source": "月", "translation": "", "status": "success"}]),
        _cli_reply(results=[{"source": "月", "translation": "failed", "status": "error"}]),
        _cli_reply(results=[{"source": "月", "translation": "x\ud800", "status": "success"}]),
    ):
        path.write_bytes(b"last good export")
        with pytest.raises(ValueError):
            write_csv(reply, path)
        assert path.read_bytes() == b"last good export"
        assert list(tmp_path.iterdir()) == [path]


def test_cli_continues_after_local_save_failure_and_retries_failed_rows(monkeypatch, tmp_path):
    import sys

    from scripts import batch_translate_files as cli

    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.xlsx").touch()
    calls = []

    def translate(base, path, task_id, timeout, params):
        calls.append(task_id)
        result = _cli_reply(task_id)
        if task_id == "b" and calls.count("b") == 1:
            result["results"][0]["status"] = "error"
        return result

    save = cli.write_csv

    def disk(reply, path):
        if path.stem == "a" and calls.count("a") == 1:
            raise OSError("disk full")
        return save(reply, path)

    monkeypatch.setattr(cli, "translate_file", translate)
    monkeypatch.setattr(cli, "write_csv", disk)
    monkeypatch.setattr(sys, "argv", ["cli", "--src-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    assert cli.main() == 2
    assert sorted(p.name for p in tmp_path.glob("*.csv")) == ["c.csv"]
    assert cli.main() == 0
    assert calls == ["a", "b", "c", "a", "b"]
    assert len(list(tmp_path.glob("*.csv"))) == 3


def test_cli_streaming_export_matches_http_and_survives_an_interrupted_write(tmp_path, monkeypatch):
    import pytest

    from app.api.translate import _csv_chunks
    from app.schemas import translate
    from scripts.batch_translate_files import write_csv

    reply = _cli_reply(status="resumed-completed")
    reply["results"][0].update(
        source='月,\n"亮"', translation="Moon,\nlight",
        terminology_used=[{"term": "月"}], web_references=[{"url": "https://offline.invalid"}],
        web_search_triggered=True,
    )
    path = tmp_path / "test.csv"
    write_csv(reply, path)
    saved = path.read_bytes()
    assert saved == b"".join(_csv_chunks(translate.BatchTranslateResponse(**reply)))
    assert saved.startswith(b"\xef\xbb\xbf")

    def broken(_):
        yield b"incomplete"
        raise OSError("disk full")

    monkeypatch.setattr(translate, "translation_csv_chunks", broken)
    with pytest.raises(OSError):
        write_csv(reply, path)
    assert path.read_bytes() == saved and list(tmp_path.iterdir()) == [path]


def test_cli_reports_previously_failed_exports_without_overwriting_them(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import batch_translate_files as cli

    (tmp_path / "rows.xlsx").touch()
    args = ["batch", "--src-dir", str(tmp_path), "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(cli, "translate_file", lambda *args: _cli_reply())
    assert cli.main() == 0
    path = tmp_path / "rows.csv"
    failed = path.read_bytes().replace(b",success,", b",error,")
    path.write_bytes(failed)
    assert cli.main() == 2
    assert "--overwrite" in capsys.readouterr().err
    assert path.read_bytes() == failed
    monkeypatch.setattr(sys, "argv", [*args, "--overwrite"])
    assert cli.main() == 0
    assert b",success," in path.read_bytes()


def test_task_prefix_changes_survive_filename_shortening_and_sanitizing(tmp_path):
    from scripts.batch_translate_files import build_file_job

    for recursive, prefixes in (
        (True, ["en v1-", "en_v1-", "en-v1-"]),
        (True, ["章" * 92 + "1-", "章" * 92 + "2-"]),
        (False, ["章" * 92 + "1-", "章" * 92 + "2-"]),
    ):
        tasks = [
            build_file_job(tmp_path / "lines.xlsx", src_dir=tmp_path, out_dir=tmp_path,
                           task_prefix=prefix, recursive=recursive)
            for prefix in prefixes
        ]
        assert len(set(tasks)) == len(prefixes)
        assert all(len(path.name.encode()) <= 255 for _, path in tasks)


def test_batch_cli_recognizes_empty_truncated_or_unrelated_exports(tmp_path, monkeypatch):
    import sys

    from scripts import batch_translate_files as cli

    (tmp_path / "rows.xlsx").touch()
    export = tmp_path / "rows.csv"
    monkeypatch.setattr(sys, "argv", ["batch", "--src-dir", str(tmp_path), "--out-dir", str(tmp_path)])
    monkeypatch.setattr(cli, "translate_file", lambda *args: _cli_reply())
    for bad_csv in (b"", b"source,translat", b"source,translation,status\\na,,error\\n", b"name,note\\nA,B\\n"):
        export.write_bytes(bad_csv)
        assert cli.main() == 2
        assert export.read_bytes() == bad_csv


def test_batch_cli_can_reread_its_own_large_reference_columns(tmp_path, monkeypatch):
    import csv
    import sys

    from scripts import batch_translate_files as cli

    (tmp_path / "rows.xlsx").touch()
    reply = _cli_reply()
    limit = csv.field_size_limit()
    reply["results"][0]["rag_references"] = [{"source": "X" * (limit + 1)}]
    cli.write_csv(reply, tmp_path / "rows.csv")
    monkeypatch.setattr(sys, "argv", ["batch", "--src-dir", str(tmp_path), "--out-dir", str(tmp_path)])

    def unexpected_submit(*args):
        raise AssertionError("a valid CSV must be reused")

    monkeypatch.setattr(cli, "translate_file", unexpected_submit)
    assert cli.main() == 0
    assert csv.field_size_limit() == limit


def _stack_project(tmp_path, monkeypatch, *, display_is_id=False):
    from app.config import Settings
    from app.services.project_service import ProjectRegistry, ProjectResourceManager

    registry = ProjectRegistry(tmp_path)
    manager = ProjectResourceManager(registry)
    pid, profile = registry.create(name="Display only", source_lang="zh", target_lang="en", qdrant_collection="test")
    if display_is_id:
        path = profile.profile_dir / "profile.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "name": pid}))
    manager.add_terminology_table(pid, "Names", [
        {"source": "月", "translations": {"en": target}} for target in ("Moon", "Luna")
    ])
    manager.replace_style_guide(pid, "Project style", filename="guide.md")
    settings = Settings(default_project=pid, data_dir=str(tmp_path), llm_model="local-model")
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    monkeypatch.setattr("app.services.project_service.get_project_resource_manager", lambda: manager)
    return pid


def test_stack_check_uses_id_for_api_created_projects(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import verify_stack

    pid = _stack_project(tmp_path, monkeypatch)
    for selection in ([], ["--project-id", pid]):
        monkeypatch.setattr(sys, "argv", ["verify", "--skip-health", "--skip-qdrant", "--json", *selection])
        assert verify_stack.main() == 0
        data = json.loads(capsys.readouterr().out)
        assert data["project"]["name"] == "Display only"
        assert data["style_guide"]["loaded"] and data["terminology_total"] == 2


def test_stack_check_counts_all_translation_candidates(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import verify_stack

    _stack_project(tmp_path, monkeypatch, display_is_id=True)
    monkeypatch.setattr(sys, "argv", ["verify", "--skip-health", "--skip-qdrant", "--json"])
    assert verify_stack.main() == 0
    assert json.loads(capsys.readouterr().out)["terminology_total"] == 2


def test_stack_check_reports_the_live_model_without_copying_other_settings(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import verify_stack

    _stack_project(tmp_path, monkeypatch, display_is_id=True)
    monkeypatch.setattr(sys, "argv", ["verify", "--skip-qdrant", "--json"])

    def fetch(url, timeout):
        if url.endswith("/health"):
            return {"status": "ok"}
        assert url.endswith("/api/v1/config")
        return {"values": {"LLM_MODEL": "live-model", "LLM_API_KEY": "sensitive"}}

    monkeypatch.setattr(verify_stack, "fetch_json", fetch)
    assert verify_stack.main() == 0
    report = capsys.readouterr().out
    assert json.loads(report)["model"] == "live-model" and "sensitive" not in report


def test_stack_check_unhealthy_server_and_invalid_timeout_return_failure(tmp_path, monkeypatch, capsys):
    import sys

    from scripts import verify_stack

    _stack_project(tmp_path, monkeypatch, display_is_id=True)
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return {"status": "failed", "note": "not for logs"}

    monkeypatch.setattr(verify_stack, "fetch_json", fetch)
    for value in ("0", "nan", "-1", "inf", "2"):
        monkeypatch.setattr(sys, "argv", ["verify", "--skip-qdrant", "--timeout", value])
        assert verify_stack.main() != 0
    assert len(calls) == 1
    failure = capsys.readouterr()
    assert "not for logs" not in failure.err + failure.out


def test_runtime_manifest_lists_adapted_vendor_files_without_changing_source_hashes():
    import hashlib

    vendor = Path(__file__).resolve().parents[1] / "app" / "_vendor" / "term_extraction"
    manifest = json.loads((vendor / "SOURCE.json").read_text())
    changed = {
        name for name, upstream in manifest["files"].items()
        if hashlib.sha256((vendor / name).read_bytes()).hexdigest() != upstream
    }
    assert changed == set(manifest["modified_source_files"])
