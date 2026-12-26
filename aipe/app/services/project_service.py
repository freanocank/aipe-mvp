from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import unicodedata
import uuid
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, wraps
from pathlib import Path
from stat import S_ISREG
from typing import Any

from app.config import get_settings
from app.errors import StyleGuideError, TerminologyError
from app.services.language_prompts import normalize_language_preferences
from app.services.languages import (
    LanguageContractError,
    normalize_language_code,
    normalize_target_languages,
)
from app.services.style_guide_service import StyleGuideService
from app.services.terminology_service import TerminologyService
from app.utils.file_parser import parse_style_guide_bytes, parse_terminology_file
from app.utils.text_utils import (
    PRINTF_PATTERN,
    checked_text,
    parse_tag_rules,
    read_strict_json,
)

logger = logging.getLogger(__name__)

_LEGACY_DEFAULT_TAG_RULES = (
    r"<[^<>]+>",
    r"\{[^{}]*\}",
    r"%(?:\d+\$)?[a-zA-Z]",
    r"\[[^\[\]]+\]",
    r"#(?:G|C|H|R|Y)(?:\d+)?|#E(?![A-Fa-f0-9]{5})",
)
DEFAULT_TAG_RULES = (
    _LEGACY_DEFAULT_TAG_RULES[0],
    r"\$?\{[^{}]*\}",
    PRINTF_PATTERN + r"|%(?:\d+\$)?[a-zA-Z](?![a-zA-Z])",
    *_LEGACY_DEFAULT_TAG_RULES[3:],
)

PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE = "cjk_corner_to_square"
SUPPORTED_PUNCTUATION_CONVERSIONS = frozenset(
    {PUNCTUATION_CONVERSION_CJK_CORNER_TO_SQUARE}
)


_LEGACY_TABLE = "原项目术语表（历史上传）"


class ProjectProfileError(RuntimeError):
    pass


class TerminologyTableNotFound(ProjectProfileError):
    """The project exists but has no registration for the given alias."""


class StyleGuideVersionConflict(ProjectProfileError):
    """The caller edited an older revision of this project's style guide."""


class ProjectNameConflict(ProjectProfileError):
    pass


def _project_name_key(value: str) -> str:
    return unicodedata.normalize("NFC", value.strip()).casefold()


@dataclass(frozen=True)
class ProjectAsset:
    asset_id: str
    kind: str
    path: Path | None
    required: bool
    availability: str
    authority: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    distribution: str = "internal_only"
    description: str = ""
    media_type: str | None = None
    content_schema: str | None = None


@dataclass(frozen=True)
class ProjectProfile:
    name: str
    language_pair: str
    source_lang: str
    target_lang: str
    target_langs: tuple[str, ...]
    game: str
    profile_dir: Path
    api_managed: bool = False
    profile_contract_version: int = 1
    profile_status: str = "active"
    qdrant_collection: str | None = None
    reference_qdrant_collection: str | None = None
    reference_context: dict[str, Any] = field(default_factory=dict)
    collection_managed: bool = False
    # 这个项目检索时要查哪几个语料库（库表里的 id）。None = 没设置过，回落到
    # qdrant_collection 那一个。语料库是共享资产，项目只「订阅」，不拥有。
    rag_library_ids: list[str] | None = None
    tag_rules: tuple[str, ...] = DEFAULT_TAG_RULES
    # Named punctuation conversions are kept apart from Tag regexes.  Empty
    # means strict legacy protection for this project/language pair.
    punctuation_conversions: tuple[str, ...] = ()
    web_search_prefix: str | None = None
    allow_web_search: bool = True
    background: str = ""
    style_guide_path: Path | None = None
    terminology_path: Path | None = None
    # 一个项目可并存多张术语表（大库 + 本批次小库）。每项是 (别名, 文件路径)。
    terminology_tables: tuple[tuple[str, Path], ...] = ()
    prompt_notes_path: Path | None = None
    checks_path: Path | None = None
    confirmed_rules_path: Path | None = None
    vision_system_prompt: str | None = None
    distribution: str = "internal_only"
    authority_policy: tuple[str, ...] = ()
    terminology_status: dict[str, Any] = field(default_factory=dict)
    assets: dict[str, ProjectAsset] = field(default_factory=dict)
    context_pipeline_mode: str = "off"
    capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)
    module_context_views: dict[str, dict[str, Any]] = field(default_factory=dict)
    content_scope: dict[str, Any] = field(default_factory=dict)
    workflow: dict[str, Any] = field(default_factory=dict)
    gaps: tuple[dict[str, Any], ...] = ()
    language_preferences: dict[str, dict[str, str]] | None = None


def _read_profile(path: Path) -> dict[str, Any]:
    """Use the same lossless parser before both reads and read-modify-write operations."""
    try:
        document = read_strict_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ProjectProfileError(f"project profile 读取失败: {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ProjectProfileError(f"project profile 必须是对象: {path}")
    return document


def _resolve_asset(profile_dir: Path, value: str | None) -> Path | None:
    if value is not None and not isinstance(value, str):
        raise ProjectProfileError("项目资源路径必须是字符串")
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else profile_dir / p


_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ASSET_AVAILABILITY = {"included", "external", "missing"}
_CONTEXT_PIPELINE_MODES = {"off", "shadow", "enforce"}


def _mapping(value: Any, *, field_name: str, profile_path: Path) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProjectProfileError(
            f"project profile {field_name} 必须是对象: {profile_path}"
        )
    return value


def _resolve_declared_asset_path(
    profile_dir: Path, value: str, profile_path: Path
) -> Path:
    raw_path = Path(value)
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise ProjectProfileError(
            f"project asset path 必须位于 profile 目录内: {profile_path}: {value!r}"
        )
    return profile_dir / raw_path


def _parse_project_assets(
    profile_dir: Path,
    raw_assets: Any,
    profile_path: Path,
) -> dict[str, ProjectAsset]:
    declarations = _mapping(raw_assets, field_name="assets", profile_path=profile_path)
    assets: dict[str, ProjectAsset] = {}
    for asset_id, raw in declarations.items():
        if not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
            raise ProjectProfileError(
                f"project profile asset id 非法: {profile_path}: {asset_id!r}"
            )
        if not isinstance(raw, dict):
            raise ProjectProfileError(
                f"project profile asset 声明必须是对象: {profile_path}: {asset_id}"
            )

        kind = str(raw.get("kind") or "").strip()
        if not kind:
            raise ProjectProfileError(
                f"project profile asset 缺少 kind: {profile_path}: {asset_id}"
            )
        required = raw.get("required", False)
        if not isinstance(required, bool):
            raise ProjectProfileError(
                f"project profile asset required 必须是布尔值: {profile_path}: {asset_id}"
            )
        availability = str(raw.get("availability") or "included").strip().lower()
        if availability not in _ASSET_AVAILABILITY:
            raise ProjectProfileError(
                f"project profile asset availability 非法: {profile_path}: {asset_id}={availability!r}"
            )

        raw_path = str(raw.get("path") or "").strip()
        resolved_path = (
            _resolve_declared_asset_path(profile_dir, raw_path, profile_path)
            if raw_path
            else None
        )
        if availability == "included":
            if resolved_path is None:
                raise ProjectProfileError(
                    f"included project asset 缺少 path: {profile_path}: {asset_id}"
                )
            if not resolved_path.exists():
                raise ProjectProfileError(
                    f"included project asset 不存在: {resolved_path}"
                )

        authority = _mapping(
            raw.get("authority"),
            field_name=f"assets.{asset_id}.authority",
            profile_path=profile_path,
        )
        provenance = _mapping(
            raw.get("provenance"),
            field_name=f"assets.{asset_id}.provenance",
            profile_path=profile_path,
        )
        assets[asset_id] = ProjectAsset(
            asset_id=asset_id,
            kind=kind,
            path=resolved_path,
            required=required,
            availability=availability,
            authority=authority,
            provenance=provenance,
            distribution=str(raw.get("distribution") or "internal_only").strip(),
            description=str(raw.get("description") or "").strip(),
            media_type=(
                str(raw["media_type"]).strip() if raw.get("media_type") else None
            ),
            content_schema=(
                str(raw["content_schema"]).strip()
                if raw.get("content_schema")
                else None
            ),
        )
    return assets


def _parse_context_contract(
    raw: dict[str, Any],
    *,
    profile_contract_version: int,
    assets: dict[str, ProjectAsset],
    profile_path: Path,
) -> tuple[str, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if profile_contract_version >= 2:
        for field_name in ("assets", "context_pipeline", "capabilities"):
            if field_name not in raw:
                raise ProjectProfileError(
                    f"profile contract v2 缺少 {field_name}: {profile_path}"
                )

    context_pipeline = _mapping(
        raw.get("context_pipeline"),
        field_name="context_pipeline",
        profile_path=profile_path,
    )
    mode = str(context_pipeline.get("mode") or "off").strip().lower()
    if mode not in _CONTEXT_PIPELINE_MODES:
        raise ProjectProfileError(
            f"project profile context_pipeline.mode 非法: {profile_path}: {mode!r}"
        )

    raw_capabilities = _mapping(
        raw.get("capabilities"),
        field_name="capabilities",
        profile_path=profile_path,
    )
    capabilities: dict[str, dict[str, Any]] = {}
    for capability_id, declaration in raw_capabilities.items():
        if not isinstance(capability_id, str) or not capability_id.strip():
            raise ProjectProfileError(
                f"capability id 非法: {profile_path}: {capability_id!r}"
            )
        if not isinstance(declaration, dict):
            raise ProjectProfileError(
                f"capability 声明必须是对象: {profile_path}: {capability_id}"
            )
        asset_id = declaration.get("asset")
        if asset_id is not None:
            asset_id = str(asset_id).strip()
            if asset_id not in assets:
                raise ProjectProfileError(
                    f"capability 引用了未声明 asset: {profile_path}: {capability_id} -> {asset_id}"
                )
            if (
                mode == "enforce"
                and declaration.get("required") is True
                and assets[asset_id].availability != "included"
            ):
                raise ProjectProfileError(
                    f"enforce capability 的必需 asset 未包含: {profile_path}: {capability_id} -> {asset_id}"
                )
        capabilities[capability_id] = declaration

    raw_views = _mapping(
        raw.get("module_context_views"),
        field_name="module_context_views",
        profile_path=profile_path,
    )
    module_context_views: dict[str, dict[str, Any]] = {}
    for module_id, view in raw_views.items():
        if (
            not isinstance(module_id, str)
            or not module_id.strip()
            or not isinstance(view, dict)
        ):
            raise ProjectProfileError(
                f"module_context_views 声明非法: {profile_path}: {module_id!r}"
            )
        refs = view.get("capabilities", [])
        if not isinstance(refs, list) or any(not isinstance(ref, str) or ref not in capabilities for ref in refs):
            raise ProjectProfileError(
                f"module_context_views 引用了未声明 capability: {profile_path}: {module_id}"
            )
        module_context_views[module_id] = view
    return mode, capabilities, module_context_views


def _safe_project_path(project_id: str) -> Path:
    p = Path(project_id)
    if p.is_absolute() or ".." in p.parts or not project_id.strip():
        raise ProjectProfileError(f"非法 project_id: {project_id!r}")
    return p


_LEGACY_PROJECT_ALIASES = {
    "wwm/en": "wwm/zh-en",
    "isekai/de": "isekai/en-de",
    "isekai/fr": "isekai/en-fr",
}


def _split_language_pair_codes(language_pair: str) -> tuple[str | None, str | None]:
    parts = [p for p in re.split(r"[-_>/→]+", language_pair.strip()) if p]
    if len(parts) < 2:
        return None, None
    return parts[0].lower(), parts[-1].lower()


def _normalize_lang_code(value: Any) -> str:
    return str(value or "").strip().lower()


def validate_tag_rules(value: Any) -> tuple[str, ...]:
    try:
        return parse_tag_rules(value)
    except ValueError as exc:
        raise ProjectProfileError(str(exc)) from exc


def validate_punctuation_conversions(value: Any) -> tuple[str, ...]:
    """Validate the explicit punctuation policy supported by this release."""
    if value is None:
        return ()
    if not isinstance(value, list) or len(value) > 20:
        raise ProjectProfileError("punctuation_conversions 必须是最多 20 条规则的数组")
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ProjectProfileError("punctuation_conversions 中的规则必须是非空字符串")
        rule = item.strip()
        if rule not in SUPPORTED_PUNCTUATION_CONVERSIONS:
            raise ProjectProfileError(f"不支持的 punctuation conversion: {rule!r}")
        if rule not in normalized:
            normalized.append(rule)
    return tuple(normalized)


_FileVersion = bytes | None
_ResourceVersion = tuple[ProjectProfile, tuple[tuple[Path, _FileVersion], ...]]


def _file_version(path: Path) -> _FileVersion:
    """Equal-length edits can share an inode and mtime within one filesystem tick."""
    try:
        if not S_ISREG(path.stat().st_mode):
            raise ProjectProfileError(f"项目资源不是普通文件: {path}")
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").digest()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ProjectProfileError(f"无法读取项目文件: {path}: {exc}") from exc


def _resource_version(profile: ProjectProfile, paths: Sequence[Path]) -> _ResourceVersion:
    return profile, tuple((path, _file_version(path)) for path in paths)


def _registered_paths(profile: ProjectProfile, *, exclude: str | None = None) -> Iterator[Path]:
    """Files named by this profile, including references outside its directory."""
    fields = {
        "terminology": profile.terminology_path,
        "style_guide": profile.style_guide_path,
        "prompt_notes": profile.prompt_notes_path,
        "checks": profile.checks_path,
        "confirmed_rules": profile.confirmed_rules_path,
    }
    for name, path in fields.items():
        if name != exclude and path is not None:
            yield path.resolve()
    for _, path in profile.terminology_tables:
        yield path.resolve()
    for asset in profile.assets.values():
        if asset.path:
            yield asset.path.resolve()


def _other_project_paths(profile: ProjectProfile, projects: list[tuple[str, ProjectProfile]]) -> Iterator[Path]:
    for _, other in projects:
        if other.profile_dir != profile.profile_dir:
            yield other.profile_dir.resolve()
            yield from _registered_paths(other)


def collection_in_use_by_others(
    projects: list[tuple[str, ProjectProfile]],
    project_id: str,
    collection: str,
    library_id: str | None = None,
) -> bool:
    """Default, reference and manually subscribed collections all count as dependencies."""
    return any(
        other_id != project_id and (
            profile.qdrant_collection == collection
            or profile.reference_qdrant_collection == collection
            or (library_id is not None and library_id in (profile.rag_library_ids or ()))
        )
        for other_id, profile in projects
    )


def project_files_in_use(profile: ProjectProfile, projects: list[tuple[str, ProjectProfile]]) -> bool:
    """Check dependencies before removing any part of an API-managed project."""
    return any(path.is_relative_to(profile.profile_dir.resolve()) for path in _other_project_paths(profile, projects))


def _project_write(method):
    """Serialize the entire read/modify/write across workers, including alias selection."""
    @wraps(method)
    def locked(self, project_id, *args, **kwargs):
        registry = self if isinstance(self, ProjectRegistry) else self.registry
        directory = registry.get(project_id).profile_dir
        try:
            handle = (directory / ".project-write.lock").open("a")
        except OSError as exc:
            raise ProjectProfileError(f"无法锁定项目: {directory}: {exc}") from exc
        with handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            # Re-read inside the lock. A previous writer may have just replaced the profile.
            return method(self, project_id, *args, **kwargs)

    return locked


class ProjectRegistry:
    def __init__(self, projects_dir: str | Path, default_project: str | None = None):
        self.projects_dir = Path(projects_dir)
        self.default_project = default_project
        self._cache: dict[str, tuple[_FileVersion, ProjectProfile]] = {}

    def get(self, project_id: str | None = None) -> ProjectProfile:
        effective_id = project_id or self.default_project
        if not effective_id:
            raise ProjectProfileError("未指定 project_id，且未配置 DEFAULT_PROJECT")

        canonical_id = self.canonical_project_id(effective_id)
        version = _file_version(self.projects_dir / canonical_id / "profile.json")
        cached = self._cache.get(canonical_id)
        if cached is not None and version is not None and cached[0] == version:
            return cached[1]

        profile = self._load(canonical_id)
        self._cache[canonical_id] = version, profile
        return profile

    def refresh(self, project_id: str) -> ProjectProfile:
        canonical_id = self.canonical_project_id(project_id)
        self._cache.pop(canonical_id, None)
        return self.get(canonical_id)

    def list(self) -> list[tuple[str, ProjectProfile]]:
        """Return every valid project profile using its canonical relative id."""
        if not self.projects_dir.exists():
            return []
        projects: list[tuple[str, ProjectProfile]] = []
        for profile_path in sorted(self.projects_dir.glob("**/profile.json")):
            project_id = profile_path.parent.relative_to(self.projects_dir).as_posix()
            try:
                projects.append((project_id, self.get(project_id)))
            except ProjectProfileError as exc:
                logger.warning("忽略无效 project profile: %s", exc)
        return projects

    def create(
        self,
        *,
        name: str,
        source_lang: str,
        target_lang: str,
        qdrant_collection: str,
        target_langs: Sequence[str] | None = None,
        language_preferences: dict[str, dict[str, str]] | None = None,
        collection_managed: bool = False,
    ) -> tuple[str, ProjectProfile]:
        """Create an immutable-id project profile and make it immediately readable."""
        try:
            source_lang = normalize_language_code(source_lang, field_name="source_lang")
            target_lang, normalized_targets = normalize_target_languages(
                source_lang=source_lang,
                target_lang=target_lang,
                target_langs=target_langs,
            )
        except ValueError as exc:
            raise ProjectProfileError(str(exc)) from exc
        try:
            normalized_preferences = normalize_language_preferences(
                language_preferences,
                normalized_targets,
            )
        except ValueError as exc:
            raise ProjectProfileError(str(exc)) from exc

        try:
            name = checked_text(name).strip()
            checked_text(qdrant_collection)
        except ValueError as exc:
            raise ProjectProfileError("项目名称或语料库名称无效") from exc
        if not name:
            raise ProjectProfileError("项目名称不能为空")
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        # Serialize the check and publication across workers sharing the project volume.
        with (self.projects_dir / ".project-create.lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            name_key = _project_name_key(name)
            for _, existing in self.list():
                if _project_name_key(existing.name) == name_key:
                    raise ProjectNameConflict("项目名称已存在，请更换名称后重试")
                if existing.qdrant_collection == qdrant_collection:
                    raise ProjectProfileError(
                        f"Qdrant collection 已绑定其他项目: {qdrant_collection}"
                    )
            return self._publish_project(
                name, source_lang, target_lang, normalized_targets,
                normalized_preferences, qdrant_collection, collection_managed,
            )

    def _publish_project(
        self,
        name: str,
        source_lang: str,
        target_lang: str,
        normalized_targets: Sequence[str],
        normalized_preferences: dict[str, dict[str, str]],
        qdrant_collection: str,
        collection_managed: bool,
    ) -> tuple[str, ProjectProfile]:
        while True:
            project_id = f"project_{uuid.uuid4().hex[:12]}"
            profile_dir = self.projects_dir / project_id
            try:
                profile_dir.mkdir(parents=False, exist_ok=False)
            except FileExistsError:
                continue
            break

        raw = {
            "name": name,
            "game": name,
            "language_pair": f"{source_lang.upper()}-{target_lang.upper()}",
            "source_lang": source_lang,
            "target_lang": target_lang,
            "target_langs": list(normalized_targets),
            "language_preferences": normalized_preferences,
            "qdrant_collection": qdrant_collection,
            "api_managed": True,
            "collection_managed": collection_managed,
            "tag_rules": list(DEFAULT_TAG_RULES),
            "punctuation_conversions": [],
            # 项目创建后默认允许 Chat 和翻译流程使用联网搜索；如需限制，
            # 可在项目 profile 中显式设置为 false。
            "allow_web_search": True,
            "background": "Created from the Langlobal resource homepage.",
        }
        try:
            _atomic_write_text(
                profile_dir / "profile.json",
                json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
            )
            profile = self.get(project_id)
        except Exception:
            try:
                (profile_dir / "profile.json").unlink(missing_ok=True)
                profile_dir.rmdir()
            except OSError:
                pass
            raise
        return project_id, profile

    def delete(self, project_id: str) -> ProjectProfile | None:
        """Delete a project directory. Missing projects are an idempotent no-op."""
        canonical_id = self.canonical_project_id(project_id)
        profile_dir = self.projects_dir / _safe_project_path(canonical_id)
        profile_path = profile_dir / "profile.json"
        if not profile_path.exists():
            self._cache.pop(canonical_id, None)
            return None
        try:
            with (profile_dir / ".project-write.lock").open("a") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX)
                if not profile_path.exists():
                    return None
                profile = self.get(canonical_id)
                if project_files_in_use(profile, self.list()):
                    raise ProjectProfileError("其他项目仍在使用此项目的文件")
                shutil.rmtree(profile_dir)
        except FileNotFoundError:
            if profile_path.exists():
                raise
            return None
        self._cache.pop(canonical_id, None)
        return profile

    def canonical_project_id(self, project_id: str) -> str:
        candidate = _safe_project_path(project_id).as_posix()
        if (self.projects_dir / candidate / "profile.json").exists():
            return candidate

        alias = _LEGACY_PROJECT_ALIASES.get(candidate)
        if (
            alias
            and (
                self.projects_dir / _safe_project_path(alias) / "profile.json"
            ).exists()
        ):
            return alias

        target_only = self._resolve_target_only_track(candidate)
        return target_only or candidate

    def _resolve_target_only_track(self, project_id: str) -> str | None:
        parts = Path(project_id).parts
        if len(parts) != 2:
            return None
        game, target = parts
        if "-" in target or "_" in target:
            return None

        game_dir = self.projects_dir / game
        if not game_dir.is_dir():
            return None

        matches: list[str] = []
        for profile_path in game_dir.glob("*/profile.json"):
            track = profile_path.parent.name
            if "-" not in track:
                continue
            _, track_target = _split_language_pair_codes(track)
            if track_target == target.lower():
                matches.append(f"{game}/{track}")

        if len(matches) > 1:
            raise ProjectProfileError(
                f"旧式 project_id={project_id!r} 只写目标语言，匹配到多个语言对: {', '.join(sorted(matches))}"
            )
        return matches[0] if matches else None

    def _load(self, project_id: str) -> ProjectProfile:
        profile_dir = self.projects_dir / _safe_project_path(project_id)
        profile_path = profile_dir / "profile.json"
        if not profile_path.exists():
            raise ProjectProfileError(f"project profile not found: {profile_path}")

        raw = _read_profile(profile_path)
        name = str(raw.get("name") or project_id).strip()
        if not name:
            raise ProjectProfileError(f"project profile 缺少 name: {profile_path}")

        source_from_pair, target_from_pair = _split_language_pair_codes(str(raw.get("language_pair") or ""))
        raw_target_langs = raw.get("target_langs")
        if raw_target_langs is not None and (
            not isinstance(raw_target_langs, list)
            or any(not isinstance(item, str) for item in raw_target_langs)
        ):
            raise ProjectProfileError(f"project profile target_langs 必须是数组: {profile_path}")
        source_lang = _normalize_lang_code(raw.get("source_lang")) or source_from_pair or "zh"
        target_lang = (
            _normalize_lang_code(raw.get("target_lang"))
            or target_from_pair
            or (raw_target_langs[0] if raw_target_langs else "en")
        )
        try:
            target_lang, target_langs = normalize_target_languages(
                source_lang=source_lang,
                target_lang=target_lang or None,
                target_langs=raw_target_langs,
            )
        except ValueError as exc:
            raise ProjectProfileError(f"project profile 语言配置无效: {profile_path}: {exc}") from exc
        language_pair = str(raw.get("language_pair") or "").strip()
        if not language_pair and source_lang and target_lang:
            language_pair = f"{source_lang.upper()}-{target_lang.upper()}"

        allow_web_search = raw.get("allow_web_search", True)
        if not isinstance(allow_web_search, bool):
            raise ProjectProfileError(
                f"project profile allow_web_search 必须是布尔值: {profile_path}"
            )

        profile_contract_version = raw.get("profile_contract_version", 1)
        if (
            isinstance(profile_contract_version, bool)
            or not isinstance(profile_contract_version, int)
            or profile_contract_version not in {1, 2}
        ):
            raise ProjectProfileError(
                f"project profile profile_contract_version 仅支持 1 或 2: {profile_path}"
            )
        assets = _parse_project_assets(profile_dir, raw.get("assets"), profile_path)
        context_pipeline_mode, capabilities, module_context_views = (
            _parse_context_contract(
                raw,
                profile_contract_version=profile_contract_version,
                assets=assets,
                profile_path=profile_path,
            )
        )
        content_scope = _mapping(
            raw.get("content_scope"),
            field_name="content_scope",
            profile_path=profile_path,
        )
        workflow = _mapping(
            raw.get("workflow"),
            field_name="workflow",
            profile_path=profile_path,
        )
        raw_gaps = raw.get("gaps", [])
        if not isinstance(raw_gaps, list) or any(
            not isinstance(item, dict) for item in raw_gaps
        ):
            raise ProjectProfileError(
                f"project profile gaps 必须是对象数组: {profile_path}"
            )
        terminology_status = _mapping(
            raw.get("terminology_status"),
            field_name="terminology_status",
            profile_path=profile_path,
        )
        raw_authority_policy = raw.get("authority_policy", [])
        if not isinstance(raw_authority_policy, list) or any(
            not isinstance(item, str) or not item.strip()
            for item in raw_authority_policy
        ):
            raise ProjectProfileError(
                f"project profile authority_policy 必须是非空字符串数组: {profile_path}"
            )
        authority_policy = tuple(
            dict.fromkeys(item.strip() for item in raw_authority_policy)
        )
        reference_context = _mapping(
            raw.get("reference_context"),
            field_name="reference_context",
            profile_path=profile_path,
        )

        raw_tag_rules = raw.get("tag_rules", list(DEFAULT_TAG_RULES))
        if raw_tag_rules == list(_LEGACY_DEFAULT_TAG_RULES):
            # Upgrade only the exact old defaults in memory. Never rewrite custom rules.
            raw_tag_rules = list(DEFAULT_TAG_RULES)
        raw_punctuation_conversions = raw.get("punctuation_conversions", [])
        raw_rag_library_ids = raw.get("rag_library_ids")
        # 键存在与否本身就是语义：没有这个键 = 从没设置过（None），空数组 = 用户
        # 显式一个都不勾（[]）。所以这里不能把 None 归一成 []，否则历史项目会从
        # 「回落到自己的 collection」变成「不查任何库」。
        if raw_rag_library_ids is not None and (
            not isinstance(raw_rag_library_ids, list)
            or any(not isinstance(item, str) for item in raw_rag_library_ids)
        ):
            raise ProjectProfileError(
                f"project profile rag_library_ids 必须是字符串数组: {profile_path}"
            )
        try:
            language_preferences = normalize_language_preferences(
                raw.get("language_preferences"),
                target_langs,
            )
        except ValueError as exc:
            raise ProjectProfileError(
                f"project profile 语言偏好无效: {profile_path}: {exc}"
            ) from exc
        # Earlier workbench releases predate api_managed. Recognize their
        # generated IDs and creation marker without claiming file-owned assets.
        legacy_workbench = (
            profile_contract_version == 1
            and not assets
            and re.fullmatch(r"project_[0-9a-f]{12}", project_id) is not None
            and raw.get("background") == "Created from the Langlobal resource homepage."
            and isinstance(raw.get("collection_managed"), bool)
        )
        profile = ProjectProfile(
            name=name,
            language_pair=language_pair,
            source_lang=source_lang,
            target_lang=target_lang,
            target_langs=target_langs,
            game=str(raw.get("game") or "").strip(),
            profile_dir=profile_dir,
            api_managed=raw.get("api_managed", legacy_workbench) is True,
            profile_contract_version=profile_contract_version,
            profile_status=str(raw.get("profile_status") or "active").strip(),
            qdrant_collection=(
                str(raw["qdrant_collection"]).strip()
                if raw.get("qdrant_collection")
                else None
            ),
            reference_qdrant_collection=(
                str(raw["reference_qdrant_collection"]).strip()
                if raw.get("reference_qdrant_collection")
                else None
            ),
            reference_context=reference_context,
            web_search_prefix=(
                str(raw["web_search_prefix"]).strip()
                if raw.get("web_search_prefix")
                else None
            ),
            collection_managed=raw.get("collection_managed", False) is True,
            # 去重保序：档案可能被手改过，重复 id 会让同一个库被查两遍。
            rag_library_ids=(
                list(dict.fromkeys(item.strip() for item in raw_rag_library_ids if item.strip()))
                if raw_rag_library_ids is not None
                else None
            ),
            tag_rules=validate_tag_rules(raw_tag_rules),
            punctuation_conversions=validate_punctuation_conversions(
                raw_punctuation_conversions
            ),
            allow_web_search=allow_web_search,
            background=str(raw.get("background") or "").strip(),
            style_guide_path=_resolve_asset(profile_dir, raw.get("style_guide")),
            terminology_path=_resolve_asset(profile_dir, raw.get("terminology")),
            terminology_tables=_parse_terminology_tables(profile_dir, raw.get("terminology_tables")),
            prompt_notes_path=_resolve_asset(profile_dir, raw.get("prompt_notes")),
            checks_path=_resolve_asset(profile_dir, raw.get("checks")),
            confirmed_rules_path=_resolve_asset(
                profile_dir, raw.get("confirmed_rules")
            ),
            vision_system_prompt=(
                str(raw["vision_system_prompt"]).strip()
                if raw.get("vision_system_prompt")
                else None
            ),
            distribution=str(raw.get("distribution") or "internal_only").strip(),
            authority_policy=authority_policy,
            terminology_status=terminology_status,
            assets=assets,
            context_pipeline_mode=context_pipeline_mode,
            capabilities=capabilities,
            module_context_views=module_context_views,
            content_scope=content_scope,
            workflow=workflow,
            gaps=tuple(raw_gaps),
            language_preferences=language_preferences,
        )
        logger.info("project profile loaded: %s", profile.name)
        return profile

    @_project_write
    def update_tag_rules(self, project_id: str, rules: list[str]) -> ProjectProfile:
        canonical_id = self.canonical_project_id(project_id)
        normalized = validate_tag_rules(rules)
        profile_path = self.projects_dir / _safe_project_path(canonical_id) / "profile.json"
        raw = _read_profile(profile_path)
        raw["tag_rules"] = list(normalized)
        _atomic_write_text(profile_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        self._cache.pop(canonical_id, None)
        return self.get(canonical_id)

    @_project_write
    def update_punctuation_conversions(
        self,
        project_id: str,
        conversions: list[str],
    ) -> ProjectProfile:
        canonical_id = self.canonical_project_id(project_id)
        normalized = validate_punctuation_conversions(conversions)
        profile_path = self.projects_dir / _safe_project_path(canonical_id) / "profile.json"
        raw = _read_profile(profile_path)
        raw["punctuation_conversions"] = list(normalized)
        _atomic_write_text(profile_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        self._cache.pop(canonical_id, None)
        return self.get(canonical_id)

    @_project_write
    def update_language_preferences(
        self,
        project_id: str,
        language_preferences: dict[str, dict[str, str]],
    ) -> ProjectProfile:
        canonical_id = self.canonical_project_id(project_id)
        current = self.get(canonical_id)
        try:
            normalized = normalize_language_preferences(
                language_preferences,
                current.target_langs,
            )
        except ValueError as exc:
            raise ProjectProfileError(str(exc)) from exc
        profile_path = self.projects_dir / _safe_project_path(canonical_id) / "profile.json"
        raw = _read_profile(profile_path)
        raw["language_preferences"] = normalized
        _atomic_write_text(
            profile_path,
            json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
        )
        self._cache.pop(canonical_id, None)
        return self.get(canonical_id)

    @_project_write
    def update_rag_library_ids(
        self,
        project_id: str,
        library_ids: list[str],
    ) -> ProjectProfile:
        """覆盖式写入项目订阅的语料库 id（项目只订阅，不拥有库）。

        空数组必须真的落下 ``"rag_library_ids": []``，而不是删掉键：``[]`` 表示
        用户显式一个都不勾，与键缺失（None → 回落到项目自己的 collection）是
        两回事。未知 id 的合法性由接口层对着库表校验，这里只管原子落盘。
        """

        canonical_id = self.canonical_project_id(project_id)
        normalized = list(dict.fromkeys(str(item).strip() for item in library_ids if str(item).strip()))
        profile_path = self.projects_dir / _safe_project_path(canonical_id) / "profile.json"
        raw = _read_profile(profile_path)
        raw["rag_library_ids"] = normalized
        _atomic_write_text(profile_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        self._cache.pop(canonical_id, None)
        return self.get(canonical_id)


class ProjectResourceManager:
    def __init__(self, registry: ProjectRegistry):
        self.registry = registry
        self._terminology: dict[tuple[str, str], tuple[_ResourceVersion, TerminologyService]] = {}
        self._style_guides: dict[tuple[Path, str], tuple[_ResourceVersion, StyleGuideService]] = {}
        self._project_contexts: dict[Path, tuple[_ResourceVersion, Any]] = {}

    def profile(self, project_id: str | None = None) -> ProjectProfile:
        return self.registry.get(project_id)

    def _shared_files(self, profile: ProjectProfile, *, exclude: str | None = None) -> set[Path]:
        # Only inspect other projects during edits. The translation hot path
        # depends on the active profile alone.
        paths = set(_registered_paths(profile, exclude=exclude))
        paths.update(_other_project_paths(profile, self.registry.list()))
        return paths

    def terminology(
        self,
        project_id: str | None = None,
        *,
        target_lang: str | None = None,
    ) -> TerminologyService:
        profile = self.profile(project_id)
        active_target = normalize_language_code(
            target_lang or profile.target_lang,
            field_name="target_lang",
        )
        if active_target not in profile.target_langs:
            raise ProjectProfileError("target_lang 未包含在项目 target_langs 中")
        cache_key = (profile.profile_dir.as_posix(), active_target)
        paths = _terminology_paths(profile)
        version = _resource_version(profile, paths)
        cached = self._terminology.get(cache_key)
        if cached is not None and cached[0] == version:
            return cached[1]

        svc = TerminologyService()
        # 同一 source 可能来自多张术语表：这里**全部**下发，让模型看到候选，
        # 而不是在加载阶段就丢掉其中一个。
        entries = [
            {
                "source": item["source"],
                "target": item["translations"][active_target],
                **({"category": item["category"]} if item.get("category") else {}),
                **({"notes": item["notes"]} if item.get("notes") else {}),
                **({"table": item["table"]} if item.get("table") else {}),
            }
            for item in self._read_terminology(profile, paths)
            if item.get("translations", {}).get(active_target)
        ]
        svc.load(entries)
        self._terminology[cache_key] = version, svc
        return svc

    def multilingual_terminology(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """合并项目下**所有**术语表；不同表之间的重复 source 全部保留。"""

        profile = self.profile(project_id)
        return self._read_terminology(profile, _terminology_paths(profile))

    @staticmethod
    def _read_terminology(profile: ProjectProfile, paths: Sequence[Path]) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        aliases = {path: name for name, path in profile.terminology_tables}
        for path in paths:
            rows = _load_multilingual_entries(path, profile)
            if path in aliases:
                for row in rows:
                    row["table"] = aliases[path]
            entries.extend(rows)
        return entries

    @_project_write
    def set_linked_terminology(self, project_id: str, items: list[dict]) -> dict:
        profile = self.profile(project_id)
        entries = []
        for item in items:
            source_lang = normalize_language_code(checked_text(item.get("source_lang", "")))
            target_lang = normalize_language_code(checked_text(item.get("target_lang", "")))
            if source_lang != profile.source_lang or target_lang not in profile.target_langs:
                continue
            source, target = item.get("source"), item.get("target")
            if not isinstance(source, str) or not source.strip() or not isinstance(target, str) or not target.strip():
                raise ValueError("已确认术语缺少原文或译名")
            entries.append({"source": source, "translations": {target_lang: target},
                            "category": item.get("category", ""), "notes": item.get("notes", ""),
                            "table": item.get("table", "术语库")})
        entries = _normalize_multilingual_entries(entries, profile.target_langs)
        path = profile.profile_dir / "linked_terminology.json"
        content = json.dumps({"schema_version": 2, "items": entries}, ensure_ascii=False, sort_keys=True) + "\n"
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            if path.resolve() in self._shared_files(profile):
                raise ProjectProfileError("关联术语文件被其他项目或资料引用，无法覆盖")
            _atomic_write_text(path, content)
            self._evict_terminology(profile)
        return {"total": len(entries)}

    def terminology_tables(self, project_id: str | None = None) -> list[dict[str, Any]]:
        """列出项目已登记的术语表（别名 + 条目数），供界面并列展示。"""

        return _table_summaries(self.profile(project_id))

    @_project_write
    def add_terminology_table(
        self,
        project_id: str | None,
        alias: str,
        entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """新增独立术语表，重名时追加编号。"""

        profile = self.profile(project_id)
        normalized_alias = _table_alias(alias)
        if not normalized_alias:
            raise ProjectProfileError("术语表名称不能为空")
        if any(part in {"", ".", ".."} for part in normalized_alias.split("/")) or not normalized_alias.isprintable():
            raise ProjectProfileError("术语表名称包含无法访问的路径段或控制字符")
        if len(normalized_alias) > 100:
            raise ProjectProfileError("术语表名称最长 100 个字符")
        # Every upload is independent, including identical names and slug collisions.
        existing = {item["alias"].casefold() for item in self.terminology_tables(project_id)}
        existing.add(_LEGACY_TABLE.casefold())
        normalized_alias = _unique_table_alias(normalized_alias, existing)
        normalized = _normalize_multilingual_entries(entries, profile.target_langs, table=normalized_alias)
        path = profile.profile_dir / f"terminology.{uuid.uuid4().hex}.json"
        _persist_multilingual_project_terminology(path, normalized)

        tables = list(profile.terminology_tables)
        tables.append((normalized_alias, path))
        try:
            _set_profile_terminology_tables(profile.profile_dir, tables)
        except (ProjectProfileError, OSError):
            # Only this invocation's unpublished UUID file belongs to us.
            path.unlink(missing_ok=True)
            raise
        self._reload_profile(profile)
        self._evict_terminology(profile)
        return {
            "alias": normalized_alias,
            "total": len(normalized),
            "tables": self.terminology_tables(project_id),
        }

    @_project_write
    def remove_terminology_table(self, project_id: str | None, alias: str) -> list[dict[str, Any]]:
        """删除一张术语表及其文件；删错上传的表就靠这个撤回。"""

        profile = self.profile(project_id)
        alias = _table_alias(alias)
        target = next(
            ((name, item) for name, item in profile.terminology_tables if name == alias),
            None,
        )
        if target is None and alias == _LEGACY_TABLE and profile.terminology_path:
            target = (alias, profile.terminology_path)
        if target is None:
            raise TerminologyTableNotFound(f"术语表不存在：{alias}")
        path = target[1]
        remaining = [(name, item) for name, item in profile.terminology_tables if name != alias]
        profile_path = profile.profile_dir / "profile.json"
        before = profile_path.read_text(encoding="utf-8")
        remaining_profile = replace(
            profile, terminology_tables=tuple(remaining),
            terminology_path=None if path == profile.terminology_path else profile.terminology_path,
        )
        # Validate survivors before changing either the registration or its files.
        summaries = _table_summaries(remaining_profile)
        referenced = self._shared_files(remaining_profile, exclude="terminology")
        # 先原子切换登记。项目外部的文件、共享引用只解除绑定。
        _set_profile_terminology_tables(
            profile.profile_dir, remaining, clear_legacy=path == profile.terminology_path,
        )
        if (_owns_file(profile, path) and path.resolve() not in referenced
                and path.name not in {"profile.json", "linked_terminology.json"}):
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                _atomic_write_text(profile_path, before)
                raise ProjectProfileError("术语表文件删除失败，已保留登记") from exc
        self._reload_profile(profile)
        self._evict_terminology(profile)
        return summaries

    def _reload_profile(self, profile: ProjectProfile) -> None:
        """登记项改完后让注册表缓存失效，下一次读取拿到新结构。"""

        try:
            rel = profile.profile_dir.relative_to(self.registry.projects_dir).as_posix()
        except ValueError:
            return
        self.registry._cache.pop(rel, None)

    @_project_write
    def replace_multilingual_terminology(
        self,
        project_id: str | None,
        entries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return self._store_multilingual_terminology(self.profile(project_id), entries)

    def _store_multilingual_terminology(
        self, profile: ProjectProfile, entries: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Caller holds the project write lock for the entire replacement."""
        normalized = _normalize_multilingual_entries(entries, profile.target_langs)
        current = profile.terminology_path
        shared = self._shared_files(profile, exclude="terminology")
        if (current and _owns_file(profile, current) and current.resolve() not in shared
                and re.fullmatch(r"terminology\.multilingual(?:\.[0-9a-f]{32})?\.json", current.name)):
            path = current
        else:
            path = profile.profile_dir / "terminology.multilingual.json"
            if path.exists() or path.resolve() in shared or path.is_symlink():
                path = profile.profile_dir / f"terminology.multilingual.{uuid.uuid4().hex}.json"
        _persist_multilingual_project_terminology(path, normalized)
        if path != current:
            try:
                _set_profile_asset(profile.profile_dir, "terminology", path)
            except (OSError, ProjectProfileError):
                path.unlink(missing_ok=True)
                raise
            self._reload_profile(profile)
        self._evict_terminology(profile)
        return normalized

    @_project_write
    def replace_terminology(
        self,
        project_id: str | None,
        entries: list[dict[str, Any]],
        *,
        target_lang: str | None = None,
    ) -> TerminologyService:
        profile = self.profile(project_id)
        active_target = normalize_language_code(
            target_lang or profile.target_lang,
            field_name="target_lang",
        )
        if active_target not in profile.target_langs:
            raise ProjectProfileError("target_lang 未包含在项目 target_langs 中")

        # 双语上传只替换历史单表中的一个语言。具名表和关联库不属于此写入范围。
        merged = []
        if profile.terminology_path:
            for row in _load_multilingual_entries(profile.terminology_path, profile):
                translations = dict(row["translations"])
                if active_target not in translations:
                    merged.append(row)
                else:
                    del translations[active_target]
                    if translations:
                        merged.append({**row, "translations": translations})

        # 只在原文、分类和备注一一对应时合回同一行，避免跨语种借用候选。
        incoming = []
        for row in entries:
            source = _term_text(row.get("source"), "source")
            target = _term_text(row.get("target"), "target")
            if source and target:
                incoming.append({**row, "source": source, "translations": {active_target: target}})

        def identity(row):
            return tuple(str(row.get(key) or "").strip() for key in ("source", "category", "notes", "table"))

        old_counts = Counter(map(identity, merged))
        new_counts = Counter(map(identity, incoming))
        by_key = {identity(row): row for row in merged}
        for row in incoming:
            key = identity(row)
            if old_counts[key] == new_counts[key] == 1:
                by_key[key]["translations"].update(row["translations"])
            else:
                merged.append(row)
        self._store_multilingual_terminology(profile, merged)
        return self.terminology(project_id, target_lang=active_target)

    @staticmethod
    def style_target(profile: ProjectProfile, target_lang: str | None) -> str:
        try:
            target = normalize_language_code(
                profile.target_lang if target_lang is None else target_lang, field_name="target_lang"
            )
        except ValueError as exc:
            raise LanguageContractError("language_pair_invalid", str(exc)) from exc
        if target not in profile.target_langs:
            raise LanguageContractError("language_target_not_configured", "目标语言不在当前项目中")
        return target

    @staticmethod
    def _legacy_style_target(profile: ProjectProfile, text: str) -> str | None:
        # Older uploads lost the original filename. Only trust explicit headings
        # (e.g. "FR注意点" / "FR"), never incidental codes in the rules.
        headings = [line.strip(" #*\t:：").casefold() for line in text[:512].splitlines()[:3]]
        matches = {
            lang for lang in profile.target_langs
            if any(re.fullmatch(rf"{lang}(?:[ _-]*(?:注意点|注意事项|风格指南|sg|style guide))?", line)
                   for line in headings)
        }
        return next(iter(matches)) if len(matches) == 1 else None

    def style_guide(
        self, project_id: str | None = None, *, target_lang: str | None = None
    ) -> StyleGuideService:
        profile = self.profile(project_id)
        target = self.style_target(profile, target_lang)
        key = (profile.profile_dir, target)
        path = profile.profile_dir / f"style_guide.{target}.json"
        paths = [path, profile.style_guide_path] if profile.style_guide_path else [path]
        version = _resource_version(profile, paths)
        cached = self._style_guides.get(key)
        if cached is not None and cached[0] == version:
            return cached[1]

        svc = StyleGuideService()
        try:
            if path.is_file():
                document = read_strict_json(path.read_bytes())
                svc.load(document["rules"], filename=document["filename"])
            elif profile.style_guide_path is not None:
                path = profile.style_guide_path
                text = parse_style_guide_bytes(path.read_bytes(), path.name)
                legacy_target = self._legacy_style_target(profile, text) if len(profile.target_langs) > 1 else target
                if legacy_target in (None, target):
                    svc.load(text, filename=path.name)
                    svc.legacy_shared = legacy_target is None
        except (OSError, ValueError, KeyError, TypeError, StyleGuideError) as exc:
            raise ProjectProfileError(f"风格指南加载失败: {path}: {exc}") from exc
        self._style_guides[key] = version, svc
        return svc

    @_project_write
    def replace_style_guide(
        self, project_id: str | None, content: str, filename: str | None = None,
        *, target_lang: str | None = None, expected_version: str | None = None,
    ) -> StyleGuideService:
        profile = self.profile(project_id)
        target = self.style_target(profile, target_lang)
        if expected_version is not None:
            current = self.style_guide(project_id, target_lang=target)
            if current.version != expected_version:
                raise StyleGuideVersionConflict("文档已被其他人修改，请保留当前修改并重新打开最新版本")
            filename = str(current.info()["filename"] or "style_guide.md")
        svc = StyleGuideService()
        svc.load(content, filename=filename)
        localized = profile.profile_dir / f"style_guide.{target}.json"
        shared = self._shared_files(profile, exclude="style_guide")
        path = profile.style_guide_path or profile.profile_dir / "style_guide.md"
        if path.suffix.lower() == ".docx":
            path = profile.profile_dir / "style_guide.md"
        if (len(profile.target_langs) > 1 or localized.is_file()
                or not _owns_file(profile, path) or path.resolve() in shared
                or (path != profile.style_guide_path and path.exists())):
            if localized.resolve() in shared:
                raise ProjectProfileError("此语种的风格指南被其他项目或资料引用，无法覆盖")
            # Keep source name and parsed rules together. Never overwrite the
            # legacy asset, which other targets may still be using.
            document = {"filename": filename or f"style_guide.{target}.md", "rules": svc.get_rules()}
            _atomic_write_text(localized, json.dumps(document, ensure_ascii=False))
        else:
            _atomic_write_text(path, svc.get_rules())
            if profile.style_guide_path != path:
                try:
                    _set_profile_asset(profile.profile_dir, "style_guide", path)
                except (OSError, ProjectProfileError):
                    path.unlink(missing_ok=True)
                    raise
                self._reload_profile(profile)
        self._style_guides.pop((profile.profile_dir, target), None)
        return svc

    def prompt_notes(self, project_id: str | None = None) -> str:
        profile = self.profile(project_id)
        if profile.prompt_notes_path is None or not profile.prompt_notes_path.exists():
            return ""
        return profile.prompt_notes_path.read_text(encoding="utf-8").strip()

    def project_context(self, project_id: str | None = None):
        from app.services.project_context_service import ProjectContextService

        profile = self.profile(project_id)
        paths = [
            asset.path for asset in profile.assets.values()
            if asset.path is not None and asset.availability == "included"
            and asset.kind in {"entity_registry", "context_rules", "scene_registry"}
        ]
        version = _resource_version(profile, paths)
        cached = self._project_contexts.get(profile.profile_dir)
        if cached is not None and cached[0] == version:
            return cached[1]
        service = ProjectContextService(profile)
        self._project_contexts[profile.profile_dir] = version, service
        return service


    def evict(self, profile: ProjectProfile) -> None:
        self._evict_terminology(profile)
        self._project_contexts.pop(profile.profile_dir, None)
        for key in [key for key in self._style_guides if key[0] == profile.profile_dir]:
            self._style_guides.pop(key, None)

    def _evict_terminology(self, profile: ProjectProfile) -> None:
        prefix = profile.profile_dir.as_posix()
        for cache_key in [key for key in self._terminology if key[0] == prefix]:
            self._terminology.pop(cache_key, None)


def _owns_file(profile: ProjectProfile, path: Path) -> bool:
    return not path.is_symlink() and path.resolve().parent == profile.profile_dir.resolve()


def _term_text(value: Any, field: str) -> str:
    if value is None:
        return ""
    try:
        return checked_text(value).strip()
    except ValueError as exc:
        raise ProjectProfileError(f"术语字段 {field} 必须是有效文本") from exc


def _load_project_terminology(path: Path, profile: ProjectProfile) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            obj = read_strict_json(path.read_bytes())
        except (OSError, ValueError) as exc:
            raise ProjectProfileError(f"术语 JSON 读取失败: {path}: {exc}") from exc
        if isinstance(obj, dict) and "source" in obj and ("target" in obj or "translations" in obj):
            return [obj]
        rows = obj.get("items") if isinstance(obj, dict) else obj
        if isinstance(rows, list):
            if not all(isinstance(row, dict) for row in rows):
                raise ProjectProfileError("术语 JSON 的每一行都必须是对象")
            return rows
        raise ProjectProfileError(f"术语 JSON 必须是数组或包含 items 数组: {path}")

    try:
        return parse_terminology_file(path, source_lang=profile.source_lang, target_lang=profile.target_lang)
    except TerminologyError as exc:
        raise ProjectProfileError(f"术语表加载失败: {path}: {exc}") from exc


def _load_multilingual_entries(path: Path, profile: ProjectProfile) -> list[dict[str, Any]]:
    """统计、检索和更新共用读取规则。旧双语行仅属于项目主目标语言。"""
    if not path.is_file():
        raise ProjectProfileError("已登记的术语表文件缺失，请恢复文件或解除登记")
    entries = _load_project_terminology(path, profile)
    for entry in entries:
        if "translations" not in entry and "target" in entry:
            entry["translations"] = {profile.target_lang: entry["target"]}
    return _normalize_multilingual_entries(entries, profile.target_langs)


def _normalize_multilingual_entries(
    entries: list[dict[str, Any]],
    target_langs: Sequence[str],
    *,
    table: str | None = None,
) -> list[dict[str, Any]]:
    """规范化一张术语表的条目。

    保留同表或跨表的语境变体，方便模型按语境选词。
    """

    allowed = set(target_langs)
    normalized: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ProjectProfileError("术语条目必须是对象")
        source = _term_text(entry.get("source"), "source")
        if not source:
            raise ProjectProfileError("术语原文不能为空")
        raw_translations = entry.get("translations")
        if not isinstance(raw_translations, dict):
            raise ProjectProfileError("术语的 translations 必须是对象")
        translations: dict[str, str] = {}
        for code, value in raw_translations.items():
            lang = _term_text(code, "language").lower()
            if lang not in allowed:
                continue
            text = _term_text(value, f"translations.{lang}")
            if text:
                if lang in translations and translations[lang] != text:
                    raise ProjectProfileError(f"术语存在重复且不一致的语言列：{lang}")
                translations[lang] = text
        item: dict[str, Any] = {"source": source, "translations": translations}
        for key in ("category", "notes"):
            if value := _term_text(entry.get(key), key):
                item[key] = value
        # 记下条目来自哪张表，便于界面按来源并列展示、由译员判断语境。
        resolved_table = _term_text(entry.get("table"), "table") or _term_text(table, "table")
        if resolved_table:
            item["table"] = resolved_table
        normalized.append(item)
    return normalized


def _table_alias(value: Any) -> str:
    return unicodedata.normalize("NFC", " ".join(_term_text(value, "alias").split()))


def _unique_table_alias(base: str, existing: set[str]) -> str:
    alias = base
    number = 2
    while alias.casefold() in existing:
        alias = f"{base[:90]} ({number})"
        number += 1
    return alias


def _parse_terminology_tables(
    profile_dir: Path,
    raw: Any,
) -> tuple[tuple[str, Path], ...]:
    """Reject incomplete registrations before an edit could drop them permanently."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ProjectProfileError("terminology_tables 必须为数组")
    tables: list[tuple[str, Path]] = []
    paths: set[Path] = set()
    seen: set[str] = {_LEGACY_TABLE.casefold()}
    for item in raw:
        if not isinstance(item, dict):
            raise ProjectProfileError("terminology_tables 条目必须为对象")
        alias = _table_alias(item.get("alias"))
        path = _resolve_asset(profile_dir, item.get("path"))
        if not alias or path is None or not item["path"].strip():
            raise ProjectProfileError("术语表登记缺少名称或路径")
        if path.resolve() in paths:
            raise ProjectProfileError("术语表登记路径重复")
        paths.add(path.resolve())
        alias = _unique_table_alias(alias, seen)
        seen.add(alias.casefold())
        tables.append((alias, path))
    return tuple(tables)


def _set_profile_terminology_tables(
    profile_dir: Path,
    tables: Sequence[tuple[str, Path]],
    *,
    clear_legacy: bool = False,
) -> None:
    """把多术语表登记写回 profile.json（相对路径，便于整体搬迁）。"""

    profile_path = profile_dir / "profile.json"
    raw = _read_profile(profile_path)
    if clear_legacy:
        raw["terminology"] = None
    raw["terminology_tables"] = [
        {
            "alias": alias,
            "path": Path(os.path.relpath(path.resolve(), start=profile_dir.resolve())).as_posix(),
        }
        for alias, path in tables
    ]
    _atomic_write_text(profile_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")


def _registered_tables(profile: ProjectProfile) -> list[tuple[str, Path]]:
    """A registered path must remain visible even if its file disappears."""
    tables = list(profile.terminology_tables)
    legacy = profile.terminology_path
    if legacy and legacy not in {path for _, path in tables}:
        tables.append((_LEGACY_TABLE, legacy))
    return tables


def _table_summaries(profile: ProjectProfile) -> list[dict[str, Any]]:
    return [
        {"alias": alias, "path": path.name, "total": len(_load_multilingual_entries(path, profile))}
        for alias, path in _registered_tables(profile)
    ]


def _terminology_paths(profile: ProjectProfile) -> list[Path]:
    paths = [path for _, path in _registered_tables(profile)]
    linked = profile.profile_dir / "linked_terminology.json"
    if linked.exists() and linked not in paths:
        paths.append(linked)
    return paths


def _persist_multilingual_project_terminology(
    path: Path,
    entries: list[dict[str, Any]],
) -> None:
    _atomic_write_text(
        path,
        json.dumps(
            {"schema_version": 2, "items": entries},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )


def _set_profile_asset(profile_dir: Path, key: str, path: Path | None) -> None:
    profile_path = profile_dir / "profile.json"
    raw = _read_profile(profile_path)
    raw[key] = Path(os.path.relpath(path.resolve(), start=profile_dir.resolve())).as_posix() if path else None
    _atomic_write_text(profile_path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


@lru_cache
def get_project_registry() -> ProjectRegistry:
    settings = get_settings()
    return ProjectRegistry(settings.projects_dir, settings.default_project)


@lru_cache
def get_project_resource_manager() -> ProjectResourceManager:
    return ProjectResourceManager(get_project_registry())


def reset_project_services() -> None:
    get_project_registry.cache_clear()
    get_project_resource_manager.cache_clear()


__all__ = [
    "ProjectAsset",
    "ProjectProfile",
    "ProjectProfileError",
    "ProjectRegistry",
    "ProjectResourceManager",
    "get_project_registry",
    "get_project_resource_manager",
    "reset_project_services",
]
