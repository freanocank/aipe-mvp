# AIPE Operations

Run these commands from `aipe/`. [Start the services](../QUICKSTART.md) first. For a new project, [create a profile](#add-a-project-profile) and prepare its files before running the checks below.

## Verify The Stack

```bash
docker compose exec api python -m scripts.verify_stack
```

Checks:

- API health endpoint
- active `LLM_MODEL` from the running API, or the local setting with `--skip-health`
- `DEFAULT_PROJECT`
- project profile loading
- all translation candidates for the primary target language and its style guide
- Qdrant point count for the profile collection

Pass the project ID recorded in the API response or its relative directory. For example,

```bash
docker compose exec api python -m scripts.verify_stack --project-id wwm/zh-en
```

If project dependencies are installed in the local Python environment, the same
script can also run as `python3 -m scripts.verify_stack`.

## Run Checks

Docker runtime, matching the API container:

```bash
python3 -m scripts.run_checks
```

Target selected tests:

```bash
python3 -m scripts.run_checks tests/test_project_profiles.py tests/test_ops_scripts.py
```

Local Python runtime:

```bash
python3 -m scripts.run_checks --local
```

For a clean local install use Python 3.12 and `uv sync --locked`. The first build
needs access to the pinned [jieba compatibility patch](https://github.com/fxsjy/jieba/pull/820)
or an existing cache of that exact archive. Both dependency files pin the commit and SHA-256.
Run `uv run --locked python -W error -m pytest -q -rs` with a disposable Qdrant instance
and check the final summary for skipped integration tests. Use an isolated data directory.
Keep production configuration and live collections out of the test environment.

## Translate a directory of workbooks

```bash
python -m scripts.batch_translate_files --src-dir input --out-dir output --task-prefix demo-
```

The command submits `.xlsx` files to the local HTTP service. Use `--recursive` for
subdirectories. The service resolves omitted language, project, batch size, clustering,
dialog detection and retrieval settings. Web searches and vision analysis require
`--enable-web-search` and `--enable-vision` respectively. Only enable them for approved data.
The project and service must also permit web searches.

The command writes a temporary CSV and replaces the destination once every row succeeds.
A failed or unreadable file leaves the previous export intact and the command continues
with other workbooks. Check the exit code and row status. Use `--overwrite` to resubmit
and replace the local export. The server resumes the same task and retries failed rows.
Use a new `--task-prefix` when the input, project resources or effective settings changed.
Keep prefixes and relative filenames stable for retries. Prefixes affected by sanitizing
or truncation now contribute to the generated suffix.

## Keep progress consistent across workers

Point all API workers, import commands and migration scripts at the same persistent
`PROGRESS_DIR` on a filesystem with POSIX advisory locks and atomic rename support.
Back up the directory with its hidden files, including `.*.progress.jsonl` for active tasks
and `.rag/*.version` for corpus changes. Pause writers before backing up or restoring
progress, project files and the corresponding Qdrant data. Resume a failed task with
its original options and task ID. On HTTP 409 check for a running writer first.
Keep the original progress and choose a new ID if the inputs or resources differ.

Writing directly to Qdrant bypasses the engine's version tracking. After an external
edit, restart workers and use fresh task IDs and import checkpoints. Existing non-Chinese
corpora can be reindexed to take advantage of the updated Unicode sparse tokenization.
Validate a separate collection before switching a live project.

A registered glossary must be readable. Restore a missing file or remove its registration.
Deleting a project that still owns files referenced by another project returns HTTP 409.
Copy the shared references to an independent location and update the referencing project first.

## Add A Project Profile

```bash
python3 -m scripts.create_project_profile nrc/zh-en \
  --game "New Game" \
  --language-pair ZH-EN \
  --style-guide data/style_guide/new_game.md \
  --terminology data/terminology/new_game_terms.xlsx \
  --qdrant-collection nrc_en_corpus \
  --web-search-prefix "New Game"
```

The script writes `data/projects/<game>/<source-target>/profile.json` and stores asset
paths relative to the profile directory. It refuses to overwrite an existing
profile unless `--force` is passed.

For confidential projects, add `--disable-web-search`. The generated profile then
enforces `allow_web_search=false` even if a request enables Web search.

## Resume an Excel corpus import

Run `python -m scripts.ingest_corpus --corpus path/to/corpus.xlsx --progress path/to/progress.json`.
The checkpoint binds the ordered input, language pair, collection revision, Qdrant destination,
embedding endpoint, model and vector dimensions. Use a separate checkpoint after changing these
or if an older checkpoint lacks a digest. A new progress file starts indexing at the first
selected row and leaves existing points in place.

`--reset` deletes the configured collection before reindexing. Empty input leaves the collection
untouched. After a failed first batch, retry without `--reset` to restart at offset zero.

## Import SDLTM Incrementally

Dry run first:

```bash
python3 -m scripts.import_sdltm_incremental /path/to/TM_DIR \
  --collection yanyun_corpus \
  --progress data/progress/sdltm_incremental_import.json
```

Commit after reviewing the report:

```bash
python3 -m scripts.import_sdltm_incremental /path/to/TM_DIR \
  --collection yanyun_corpus \
  --progress data/progress/sdltm_incremental_import.json \
  --commit
```

The import script deduplicates incoming SDLTM pairs, scans existing Qdrant
payload before embedding, skips equal-or-better existing pairs, and reuses
existing vectors for quality upgrades. Check the requested language pair against the SDLTM
culture metadata. Disabled records and file-backed entries remain untouched. An upgrade preserves
the original context and metadata. If obsolete points could not be removed after an upgrade,
rerun the same import to finish the pending cleanup. Review its dry run first.

When running through Docker, mount the TM directory into the one-off container:

```bash
docker compose run --rm \
  -v "/path/to/TM_DIR:/tm:ro" \
  --entrypoint python api \
  -m scripts.import_sdltm_incremental /tm \
  --collection yanyun_corpus
```

## Clean Docker Leftovers

Dry run:

```bash
python3 -m scripts.cleanup_dev_stack --include-build-cache
```

Execute conservative cleanup:

```bash
python3 -m scripts.cleanup_dev_stack --include-build-cache --commit
```

This removes stopped compose containers, dangling images, and optionally Docker
build cache. It does not remove Qdrant data by default.

Volume removal is explicit and destructive:

```bash
python3 -m scripts.cleanup_dev_stack --include-volumes --commit
```
