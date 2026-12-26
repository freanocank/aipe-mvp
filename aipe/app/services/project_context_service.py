from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.utils.text_utils import read_strict_json

if TYPE_CHECKING:
    from app.services.project_service import ProjectAsset, ProjectProfile


class ProjectContextError(RuntimeError):
    pass


_SUPPORTED_RULE_CONDITION_KEYS = {
    "entity_ids",
    "speaker_entity_ids",
    "content_types",
    "scene_ids",
    "relationship_stages",
    "scene_tones",
    "contains_any",
}


def format_row_context(
    *,
    speakers: list[str | None] | None = None,
    addressees: list[str | None] | None = None,
    scene_ids: list[str | None] | None = None,
    relationship_stages: list[str | None] | None = None,
    scene_tones: list[str | None] | None = None,
    context_notes: list[str | None] | None = None,
) -> str:
    """Preserve row numbers even when some metadata cells are empty or repeated."""
    columns = {
        "speaker": speakers, "addressee": addressees, "scene_id": scene_ids,
        "relationship_stage": relationship_stages, "scene_tone": scene_tones,
        "context_note": context_notes,
    }
    lines = []
    for i in range(max(len(values or []) for values in columns.values())):
        row = {
            key: values[i] for key, values in columns.items()
            if values and i < len(values) and values[i]
        }
        if row:
            lines.append(f"- 第 {i + 1} 行 " + json.dumps(row, ensure_ascii=False))
    if not lines:
        return ""
    return "以下为逐行语境，仅供理解，不要在译文中输出字段或说话人标签。\n" + "\n".join(lines)


class ProjectContextService:
    """Each module gets an independent view of its declared assets."""

    def __init__(self, profile: ProjectProfile):
        self.profile = profile
        self._views: dict[str, _ContextView] = {}

    @property
    def mode(self) -> str:
        return self.profile.context_pipeline_mode

    def _view(self, module: str) -> _ContextView:
        view = self._views.get(module)
        if view is None:
            # Do not publish partially loaded assets after a validation failure.
            view = _ContextView(self.profile, module)
            self._views[module] = view
        return view

    def render(self, sources: list[str], *, module: str = "translation", **kwargs) -> str:
        return self._view(module).render(sources, **kwargs)

    @property
    def translation_digest(self) -> str:
        return self._view("translation").digest


def _text_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def _active(record: dict[str, Any]) -> bool:
    return all(
        str(record.get(field) or "").strip().casefold() not in {"deprecated", "rejected"}
        for field in ("verification_status", "rule_status")
    )


def _facts(record: dict[str, Any], *, scene: bool = False) -> list:
    facts = record.get("facts") or []
    if not isinstance(facts, list) or any(
        not isinstance(item, dict) and not (scene and isinstance(item, str)) for item in facts
    ):
        raise ProjectContextError("语境事实列表格式错误")
    return [fact for fact in facts if isinstance(fact, str) or _active(fact)]


@dataclass
class _ContextRow:
    values: tuple[str, ...]
    selectors: dict[str, set[str]]
    scene: dict[str, Any] | None
    stage: str
    tone: str

    def matches(self, when: dict[str, list[str]]) -> bool:
        for key, options in when.items():
            if not options:
                continue
            if key == "contains_any":
                if not any(token in value for token in options for value in self.values):
                    return False
            elif self.selectors[key].isdisjoint(options):
                return False
        return True


def _row_label(indices: list[int], total: int) -> str:
    if len(indices) == total:
        return ""
    return "第 " + "、".join(str(i) for i in indices) + " 行 "


class _ContextView:
    def __init__(self, profile: ProjectProfile, module: str):
        self.profile = profile
        self.module = module
        self._entities: list[dict[str, Any]] = []
        self._relations: list[dict[str, Any]] = []
        self._rules: list[dict[str, Any]] = []
        self._scenes: list[dict[str, Any]] = []
        self._entity_by_id: dict[str, dict[str, Any]] = {}
        self._alias_ids: dict[str, set[str]] = {}
        self._scene_by_id: dict[str, dict[str, Any]] = {}
        self._rule_ids: set[tuple[str, str]] = set()
        self._authority_order = {
            issuer: index for index, issuer in enumerate(profile.authority_policy)
        }

        if profile.context_pipeline_mode != "off":
            self._load_assets(module)
        signature = (
            profile.context_pipeline_mode, profile.authority_policy, self._limits_for(module),
            self._entities, self._relations, self._rules, self._scenes,
        )
        self.digest = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def render(
        self,
        sources: list[str],
        *,
        content_type: str | None = None,
        speakers: list[str | None] | None = None,
        addressees: list[str | None] | None = None,
        dialog_id: str | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
        target_lang: str | None = None,
    ) -> str:
        if self.profile.context_pipeline_mode != "enforce":
            return ""

        # A conjunction must be true on a single row. Keep the shared entity
        # and prompt budgets, but never join a speaker to another row's scene.
        def at(values: list[str | None] | None, index: int) -> str:
            return (values[index] or "").strip() if values and index < len(values) else ""

        rows = [
            self._context_row(
                (source or "").strip(), speaker=at(speakers, i), addressee=at(addressees, i),
                scene_id=at(scene_ids, i), dialog_id=(dialog_id or "").strip(),
                stage=at(relationship_stages, i), tone=at(scene_tones, i), note=at(context_notes, i),
                content_type=content_type or "",
            )
            for i, source in enumerate(sources)
        ]
        direct_ids = {item for row in rows for item in row.selectors["entity_ids"]}
        selected_ids = direct_ids.copy()
        scene_rows: dict[tuple[int, str, str], list[int]] = {}
        for number, row in enumerate(rows, start=1):
            if row.scene:
                selected_ids.update(row.scene.get("participants", []))
                scene_rows.setdefault((id(row.scene), row.stage, row.tone), []).append(number)

        limits = self._limits_for(self.module)
        max_entities = _positive_int(limits.get("max_entities"), 12)
        max_facts = _positive_int(limits.get("max_facts_per_entity"), 3)
        max_relations = _positive_int(limits.get("max_relations"), 6)
        max_rules = _positive_int(limits.get("max_rules"), 6)
        max_chars = _positive_int(limits.get("max_chars"), 7000)

        ordered_ids = [
            entity["id"]
            for priority_ids in (direct_ids, selected_ids - direct_ids)
            for entity in self._entities
            if entity.get("id") in priority_ids
        ][:max_entities]
        selected_ids = set(ordered_ids)
        relations = self._select_relations(selected_ids, direct_ids, max_relations)
        for row in rows:
            focus = row.selectors["entity_ids"]
            if row.scene:
                focus.update(row.scene.get("participants", []))
            focus.intersection_update(selected_ids)
            neighbors = {
                endpoint for relation in relations
                if relation["from"] in focus or relation["to"] in focus
                for endpoint in (relation["from"], relation["to"])
            }
            focus.update(neighbors)
        rules = self._select_rules(rows, limit=max_rules, target_lang=target_lang or self.profile.target_lang)

        explicit_context = format_row_context(
            speakers=speakers, addressees=addressees, scene_ids=scene_ids,
            relationship_stages=relationship_stages, scene_tones=scene_tones,
            context_notes=context_notes,
        )
        if not (ordered_ids or relations or scene_rows or rules or explicit_context):
            return ""

        lines = [
            "以下内容来自项目 profile 的可追溯上下文资产；source_backed/verified 可作为参考，candidate 仅用于提醒，不得覆盖原文或客户锁定术语。"
        ]
        if explicit_context:
            lines.append(explicit_context)
        if ordered_ids:
            lines.append("实体与事实：")
            for entity_id in ordered_ids:
                entity = self._entity_by_id[entity_id]
                label = _entity_label(entity)
                facts = sorted(
                    entity.get("facts") or [],
                    key=self._record_sort_key,
                )[:max_facts]
                if not facts:
                    lines.append(f"- {label}")
                    continue
                rendered = "；".join(
                    f"{fact.get('text', '')} [{_evidence_label(fact)}]"
                    for fact in facts
                    if str(fact.get("text") or "").strip()
                )
                lines.append(f"- {label}：{rendered}" if rendered else f"- {label}")

        if relations:
            lines.append("人物/组织关系：")
            for relation in relations:
                from_label = _entity_label(self._entity_by_id.get(str(relation.get("from")), {}))
                to_label = _entity_label(self._entity_by_id.get(str(relation.get("to")), {}))
                relation_type = str(relation.get("relation_type") or "related_to")
                attributes = relation.get("attributes") if isinstance(relation.get("attributes"), dict) else {}
                detail = str(attributes.get("evidence_text") or attributes.get("note") or "").strip()
                stage = str(attributes.get("relationship_stage") or "").strip()
                suffix = "；".join(part for part in (detail, f"阶段={stage}" if stage else "") if part)
                if suffix:
                    suffix = f"（{suffix}）"
                lines.append(
                    f"- {from_label} --{relation_type}--> {to_label}{suffix} [{_evidence_label(relation)}]"
                )

        if scene_rows:
            lines.append("场景上下文：")
        for (_, stage, tone), numbers in scene_rows.items():
            selected_scene = rows[numbers[0] - 1].scene
            assert selected_scene is not None
            scene_bits = [
                str(selected_scene.get("title") or selected_scene.get("id") or "").strip(),
                f"关系阶段={stage}" if stage else "",
                f"语气={tone}" if tone else "",
            ]
            lines.append("- " + _row_label(numbers, len(rows)) + "；".join(bit for bit in scene_bits if bit))
            for fact in sorted(
                selected_scene.get("facts") or [],
                key=lambda item: self._record_sort_key(item) if isinstance(item, dict) else (0, 0),
            )[:max_facts]:
                if isinstance(fact, dict):
                    text = str(fact.get("text") or "").strip()
                    evidence = f" [{_evidence_label(fact)}]"
                else:
                    text = str(fact).strip()
                    evidence = ""
                if text:
                    lines.append(f"  - {text}{evidence}")

        if rules:
            lines.append("适用语境规则：")
            for rule, numbers in rules:
                status = str(rule.get("rule_status") or "draft")
                expectation = _format_expectation(rule.get("expect"))
                lines.append(
                    f"- {_row_label(numbers, len(rows))}{expectation} [status={status}; {_evidence_label(rule)}]"
                )

        rendered = "\n".join(lines)
        if len(rendered) > max_chars:
            suffix = "\n[profile context truncated]"
            if max_chars <= len(suffix):
                return rendered[:max_chars]
            rendered = rendered[: max_chars - len(suffix)].rstrip() + suffix
        return rendered

    def _load_assets(self, module: str) -> None:
        view = self.profile.module_context_views.get(module) or {}
        capability_ids = view.get("capabilities") if isinstance(view, dict) else None
        restrict_assets = isinstance(capability_ids, list)
        allowed_asset_ids = {
            str(self.profile.capabilities[capability_id]["asset"])
            for capability_id in (capability_ids or [])
            if capability_id in self.profile.capabilities
            and self.profile.capabilities[capability_id].get("asset")
        }
        for asset_id, asset in self.profile.assets.items():
            if restrict_assets and asset_id not in allowed_asset_ids:
                continue
            if asset.availability != "included" or asset.path is None:
                continue
            if asset.kind == "entity_registry":
                document = self._read_json(asset)
                self._load_entities(document, asset.path)
            elif asset.kind == "context_rules":
                document = self._read_json(asset)
                self._load_rules(document, asset.path)
            elif asset.kind == "scene_registry":
                document = self._read_json(asset)
                self._load_scenes(document, asset.path)

    @staticmethod
    def _read_json(asset: ProjectAsset) -> dict[str, Any]:
        assert asset.path is not None
        try:
            value = read_strict_json(asset.path.read_bytes())
        except (OSError, ValueError) as exc:
            raise ProjectContextError(f"project context asset 读取失败: {asset.path}: {exc}") from exc
        if not isinstance(value, dict):
            raise ProjectContextError(f"project context asset 顶层必须是对象: {asset.path}")
        return value

    def _load_entities(self, document: dict[str, Any], path: Path) -> None:
        if document.get("schema") not in ("aipe.entities", "lqe.entities") or document.get("version") != 1:
            raise ProjectContextError(f"entity registry schema/version 不支持: {path}")
        entities = document.get("entities")
        relations = document.get("relations")
        if not isinstance(entities, list) or not isinstance(relations, list):
            raise ProjectContextError(f"entity registry 缺少 entities/relations 数组: {path}")
        seen: set[str] = set()
        for entity in entities:
            if not isinstance(entity, dict) or not isinstance(entity.get("id"), str) or not entity["id"].strip():
                raise ProjectContextError(f"entity registry 含非法 entity: {path}")
            entity_id = entity["id"]
            if entity_id in seen or entity_id in self._entity_by_id:
                raise ProjectContextError(f"entity id 重复: {path}")
            seen.add(entity_id)
            names = entity.get("names", {})
            if not isinstance(names, dict) or not all(_text_list(names.get(k, [])) for k in ("source", "target")):
                raise ProjectContextError(f"实体别名必须为字符串数组: {path}")
            if not _active(entity):
                continue
            for alias in (*names.get("source", []), *names.get("target", [])):
                self._alias_ids.setdefault(alias.strip().casefold(), set()).add(entity_id)
            active = {**entity, "facts": _facts(entity)}
            self._entities.append(active)
            self._entity_by_id[entity_id] = active
        for relation in relations:
            if not isinstance(relation, dict) or any(
                not isinstance(relation.get(k), str) or relation[k] not in seen for k in ("from", "to")
            ):
                raise ProjectContextError(f"relation 引用了未知 entity: {path}")
            if _active(relation) and all(relation[k] in self._entity_by_id for k in ("from", "to")):
                self._relations.append(relation)

    def _load_rules(self, document: dict[str, Any], path: Path) -> None:
        if document.get("schema") not in ("aipe.context-rules", "lqe.context-rules") or document.get("version") != 1:
            raise ProjectContextError(f"context rules schema/version 不支持: {path}")
        rules = document.get("rules")
        if not isinstance(rules, list) or any(not isinstance(rule, dict) for rule in rules):
            raise ProjectContextError(f"context rules 缺少 rules 对象数组: {path}")
        for rule in rules:
            when = rule.get("when", {})
            if not isinstance(when, dict):
                raise ProjectContextError(
                    f"context rule when 必须是对象: {path}: {rule.get('id')}"
                )
            unsupported = sorted(set(when) - _SUPPORTED_RULE_CONDITION_KEYS)
            if unsupported:
                raise ProjectContextError(
                    f"context rule 含未知 when 条件: {path}: {rule.get('id')}: "
                    + ", ".join(unsupported)
                )
            if not all(_text_list(value) for value in when.values()):
                raise ProjectContextError(f"语境条件必须为字符串数组: {path}")
            priority = rule.get("priority")
            if priority is not None:
                try:
                    int(str(priority))
                except ValueError as exc:
                    raise ProjectContextError(f"语境规则优先级必须为整数: {path}") from exc
            if rule.get("id"):
                key = (str(rule["id"]).strip(), str(rule.get("target_lang") or "").strip().lower())
                if key in self._rule_ids:
                    raise ProjectContextError(f"语境规则编号重复: {path}")
                self._rule_ids.add(key)
            if _active(rule):
                self._rules.append(rule)

    def _load_scenes(self, document: dict[str, Any], path: Path) -> None:
        if document.get("schema") != "aipe.scenes" or document.get("version") != 1:
            raise ProjectContextError(f"scene registry schema/version 不支持: {path}")
        scenes = document.get("scenes")
        if not isinstance(scenes, list) or any(not isinstance(scene, dict) for scene in scenes):
            raise ProjectContextError(f"scene registry 缺少 scenes 对象数组: {path}")
        for scene in scenes:
            if not all(_text_list(scene.get(key, [])) for key in ("participants", "aliases", "triggers")):
                raise ProjectContextError(f"场景人物、别名和触发词必须为字符串数组: {path}")
            if not _active(scene):
                continue
            active = {**scene, "facts": _facts(scene, scene=True)}
            for name in (scene.get("id"), *scene.get("aliases", [])):
                if not name:
                    continue
                if not isinstance(name, str) or not name.strip():
                    raise ProjectContextError(f"场景编号无效: {path}")
                if self._scene_by_id.setdefault(name.strip(), active) is not active:
                    raise ProjectContextError(f"场景编号或别名重复: {path}")
            self._scenes.append(active)

    def _limits_for(self, module: str) -> dict[str, Any]:
        view = self.profile.module_context_views.get(module) or {}
        limits = view.get("limits")
        return limits if isinstance(limits, dict) else {}

    def _match_entities(self, value: str, *, identity: bool = False) -> set[str]:
        if not value:
            return set()
        if identity:
            if value in self._entity_by_id:
                return {value}
            exact = self._alias_ids.get(value.casefold())
            if exact:
                return exact.copy()
        return {
            entity_id for alias, entity_ids in self._alias_ids.items()
            if _contains_alias(alias, value) for entity_id in entity_ids
        }

    def _match_scene(self, source: str, dialog_id: str, scene_id: str) -> dict[str, Any] | None:
        if scene_id:
            return self._scene_by_id.get(scene_id)
        if dialog_id in self._scene_by_id:
            return self._scene_by_id[dialog_id]
        for scene in self._scenes:
            triggers = scene.get("triggers", [])
            minimum = _positive_int(scene.get("trigger_min_matches"), 1)
            if triggers and sum(token in source for token in triggers) >= minimum:
                return scene
        return None

    def _context_row(
        self, source: str, *, speaker: str, addressee: str, scene_id: str, dialog_id: str,
        stage: str, tone: str, note: str, content_type: str,
    ) -> _ContextRow:
        scene = self._match_scene(source, dialog_id, scene_id)
        stage = stage or str((scene or {}).get("relationship_stage") or "").strip()
        tone = tone or str((scene or {}).get("scene_tone") or "").strip()
        speaker_ids = self._match_entities(speaker, identity=True)
        direct = self._match_entities(source) | speaker_ids | self._match_entities(addressee, identity=True)
        return _ContextRow(
            values=(source, speaker, addressee, scene_id, stage, tone, note),
            selectors={
                "entity_ids": direct,
                "speaker_entity_ids": speaker_ids,
                "content_types": {content_type},
                "scene_ids": {scene_id, str((scene or {}).get("id") or "")},
                "relationship_stages": {stage},
                "scene_tones": {tone},
            },
            scene=scene, stage=stage, tone=tone,
        )

    def _select_relations(
        self,
        selected_ids: set[str],
        direct_ids: set[str],
        limit: int,
    ) -> list[dict[str, Any]]:
        if not selected_ids or limit <= 0:
            return []
        candidates = [
            relation
            for relation in self._relations
            if relation.get("from") in selected_ids or relation.get("to") in selected_ids
        ]
        candidates.sort(
            key=lambda relation: (
                0
                if relation.get("from") in direct_ids and relation.get("to") in direct_ids
                else 1
                if relation.get("from") in direct_ids or relation.get("to") in direct_ids
                else 2,
                *self._record_sort_key(relation),
                str(relation.get("id") or ""),
            )
        )
        return candidates[:limit]

    def _select_rules(
        self, rows: list[_ContextRow], *, limit: int, target_lang: str,
    ) -> list[tuple[dict[str, Any], list[int]]]:
        if limit <= 0:
            return []
        selected = []
        for rule in sorted(
            self._rules,
            key=lambda item: (
                *self._record_sort_key(item),
                -int(item.get("priority") or 0),
                str(item.get("id") or ""),
            ),
        ):
            rule_lang = str(rule.get("target_lang") or "").strip().lower()
            if rule_lang and rule_lang != target_lang.lower():
                continue
            matching = [i for i, row in enumerate(rows, start=1) if row.matches(rule.get("when", {}))]
            if not matching:
                continue
            selected.append((rule, matching))
            if len(selected) >= limit:
                break
        return selected

    def _record_sort_key(self, record: dict[str, Any]) -> tuple[int, int]:
        authority = record.get("authority") if isinstance(record.get("authority"), dict) else {}
        issuer = str(authority.get("issuer") or "").strip()
        authority_rank = self._authority_order.get(issuer, len(self._authority_order) + 1)
        status = str(
            record.get("verification_status")
            or record.get("rule_status")
            or "unrated"
        ).lower()
        status_rank = {
            "verified": 0,
            "confirmed": 0,
            "source_backed": 1,
            "accepted": 1,
            "draft": 2,
            "candidate": 3,
            "unverified": 4,
            "unrated": 5,
            "deprecated": 9,
            "rejected": 9,
        }.get(status, 5)
        return authority_rank, status_rank


def _contains_alias(alias: str, value: str) -> bool:
    alias = alias.strip()
    value = value.strip()
    if not alias or not value:
        return False
    if re.search(r"[\u3400-\u9fff]", alias):
        return alias in value
    return re.search(rf"(?<![\w]){re.escape(alias)}(?![\w])", value, flags=re.IGNORECASE) is not None


def _entity_label(entity: dict[str, Any]) -> str:
    names = entity.get("names") if isinstance(entity.get("names"), dict) else {}
    targets = [str(item) for item in names.get("target") or [] if str(item)]
    sources = [str(item) for item in names.get("source") or [] if str(item)]
    label = " / ".join([*targets[:2], *sources[:1]])
    return label or str(entity.get("id") or "unknown-entity")


def _evidence_label(record: dict[str, Any]) -> str:
    status = str(record.get("verification_status") or record.get("rule_status") or "unrated")
    provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    source_id = str(provenance.get("source_id") or provenance.get("source") or "unknown-source")
    coordinate = str(provenance.get("coordinate") or "").strip()
    return f"{status}; {source_id}{'@' + coordinate if coordinate else ''}"


def _format_expectation(value: Any) -> str:
    if not isinstance(value, dict):
        return str(value or "").strip()
    parts: list[str] = []
    for key, item in value.items():
        if isinstance(item, list):
            rendered = ", ".join(str(value) for value in item)
        elif isinstance(item, dict):
            rendered = ", ".join(f"{subkey}={subvalue}" for subkey, subvalue in item.items())
        else:
            rendered = str(item)
        parts.append(f"{key}={rendered}")
    return "；".join(parts)


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= 0 else default


__all__ = ["ProjectContextError", "ProjectContextService", "format_row_context"]
