"""批量翻译处理器：聚类 + 工作单元调度 + 断点续传。

设计要点：
- **结构聚类**：先把"句式高度相似"的句子聚成模板组，整组一次 LLM 调用走 ``translate_group``，
  强制使用同一目标语句式（一致性优于逐句翻译）。
- **工作单元**：每个模板组 = 一个 unit（一次 LLM 调用）；其余单句按 ``batch_size`` 切片，
  每片 = 一个 unit（串行调用 ``translate_single``）。
- **并发**：不同 unit 通过 ``asyncio.Semaphore(max_concurrent)`` 并发，每完成一个 unit 落盘。
- **断点续传**：启动时读 ``.progress.json``，跳过已完成 unit。聚类对相同输入是确定性的，
  因此 unit 索引在 resume 间稳定。
- **单句容错**：``translate_single`` / ``translate_group`` 内部已捕获异常，整组解析失败会
  自动回退到逐句翻译，不会拖垮整个批量。
- **结果顺序**：unit 内顺序对应原始输入顺序的子序列；最终返回前按原始索引重排。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Literal, Unpack

from app.config import Settings
from app.schemas.translate import BatchTranslateResponse, TranslationResult
from app.services.style_guide_service import ContentType, resolve_content_type
from app.services.translation_output import valid_translation
from app.services.translation_pipeline import TranslationOptions, TranslationPipeline
from app.utils.cluster import cluster_by_structure
from app.utils.progress_tracker import ProgressTracker

logger = logging.getLogger(__name__)


UnitKind = Literal["group", "single", "dialog"]


@dataclass(frozen=True)
class WorkUnit:
    """一次 LLM 调度单元。

    - ``kind == "group"``：``indices`` 指向同模板组的原始索引列表，整组走 ``translate_group``
    - ``kind == "single"``：``indices`` 是若干离散单句的原始索引，逐句走 ``translate_single``
    - ``kind == "dialog"``：``indices`` 已按 ``time`` 排序，整段走 ``translate_dialog``；
      ``speakers`` / ``times`` 与 ``indices`` 平行，``dialog_id`` 用于日志与 prompt
    """

    kind: UnitKind
    indices: list[int]
    speakers: list[str | None] | None = None
    times: list[float | None] | None = None
    dialog_id: str | None = None
    addressees: list[str | None] | None = None
    scene_ids: list[str | None] | None = None
    relationship_stages: list[str | None] | None = None
    scene_tones: list[str | None] | None = None
    context_notes: list[str | None] | None = None

    def context_fields(self) -> dict[str, list[str | None]]:
        fields = {
            "addressees": self.addressees,
            "scene_ids": self.scene_ids,
            "relationship_stages": self.relationship_stages,
            "scene_tones": self.scene_tones,
            "context_notes": self.context_notes,
        }
        return {
            name: values
            for name, values in fields.items()
            if values and any(value is not None for value in values)
        }


class _DialogOptions(TranslationOptions, total=False):
    addressees: list[str | None]
    scene_ids: list[str | None]
    relationship_stages: list[str | None]
    scene_tones: list[str | None]
    context_notes: list[str | None]


class BatchProcessor:
    """批量任务调度器。无状态：每次 ``process`` 自行加载 / 写入对应 task 的进度文件。"""

    def __init__(self, pipeline: TranslationPipeline, settings: Settings):
        self.pipeline = pipeline
        self.settings = settings
        self.batch_size = settings.batch_size
        self.max_concurrent = settings.max_concurrent
        self.batch_sleep = settings.batch_sleep
        self.progress_dir = settings.progress_dir

    async def process(
        self,
        texts: list[str],
        task_id: str,
        *,
        protected_tokens: list[list[str]] | None = None,
        project_id: str | None = None,
        source_lang: str | None = None,
        target_lang: str | None = None,
        enable_rag: bool = True,
        rag_threshold: float | None = None,
        rag_top_k: int | None = None,
        rag_collection: str | None = None,
        batch_size: int | None = None,
        content_types: list[str | None] | None = None,
        enable_cluster: bool | None = None,
        dialog_ids: list[str | None] | None = None,
        speakers: list[str | None] | None = None,
        times: list[float | None] | None = None,
        addressees: list[str | None] | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
        dialog_mode: bool = False,
        enable_web_search: bool = False,
        web_search_dense_threshold: float | None = None,
        enable_vision: bool = True,
        use_tm_exact_match: bool = False,
    ) -> BatchTranslateResponse:
        """执行批量翻译。返回包含全部已完成结果的响应（按原始顺序）。

        默认路径：先按 ``(source, content_type, protected_tokens)`` 去重，再结构聚类，按工作单元并发翻译。

        ``dialog_mode=True`` 启用对话路径：按 ``dialog_id`` 聚合并按 ``time`` 排序，
        整段对话一次 LLM 调用；**跳过去重和结构聚类**——同一句话在不同对话语境里译法
        可能不同，且对话中相邻句子的结构相似性是巧合，不应强制套同句式。无
        ``dialog_id`` 的行走 single unit；单条对话由 ``translate_dialog`` 保留元数据后
        委托给 ``translate_single``。

        ``content_types`` 及全部对话上下文字段均与 ``texts`` 一一对应，传入非空值时
        直接复用。单行对话仍经 ``translate_dialog`` 进入单句路径，以保留人物与场景元数据。
        """
        bs = batch_size or self.batch_size
        effective_project_id = project_id or self.settings.default_project
        effective_cluster: bool | None = None
        total_orig = len(texts)
        cts = content_types if content_types is not None else [None] * total_orig
        protected = protected_tokens if protected_tokens is not None else [[] for _ in texts]
        if len(cts) != total_orig:
            raise ValueError(f"content_types 长度({len(cts)}) 与 texts 长度({total_orig}) 不一致")
        if len(protected) != total_orig:
            raise ValueError(
                f"protected_tokens 长度({len(protected)}) 与 texts 长度({total_orig}) 不一致"
            )

        dialog_context = {}
        if dialog_mode:
            parallel_fields = {
                "dialog_ids": dialog_ids,
                "speakers": speakers,
                "times": times,
                "addressees": addressees,
                "scene_ids": scene_ids,
                "relationship_stages": relationship_stages,
                "scene_tones": scene_tones,
                "context_notes": context_notes,
            }
            for field, values in parallel_fields.items():
                if values is not None and len(values) != total_orig:
                    raise ValueError(f"{field} 长度必须与 texts 一致")
                if values is not None and any(value is not None for value in values):
                    # 仅用于比对，不把人工备注和说话人等全文重复写入进度文件。
                    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
                    dialog_context[field] = hashlib.sha256(payload.encode()).hexdigest()

            # 对话模式跳过去重：dialog 上下文影响译法，强制 1:1 映射
            unique_texts = list(texts)
            unique_types = list(cts)
            unique_protected = [list(tokens) for tokens in protected]
            orig_to_unique = list(range(total_orig))

            resolved_types = [resolve_content_type(hint) for hint in unique_types]
            units = self._build_dialog_units(
                unique_texts,
                dialog_ids or [None] * total_orig,
                speakers or [None] * total_orig,
                times or [None] * total_orig,
                addressees or [None] * total_orig,
                scene_ids or [None] * total_orig,
                relationship_stages or [None] * total_orig,
                scene_tones or [None] * total_orig,
                context_notes or [None] * total_orig,
                batch_size=bs,
                content_types=resolved_types,
            )
            n_dialog = sum(1 for u in units if u.kind == "dialog")
            covered = sum(len(u.indices) for u in units if u.kind == "dialog")
            logger.info(
                "task=%s 对话模式：总句数=%d 对话组=%d (覆盖 %d 句) 散句 unit=%d",
                task_id,
                total_orig,
                n_dialog,
                covered,
                len(units) - n_dialog,
            )
        else:
            # 1. 去重：按 (source, content_type, protected_tokens) 去重，保持首次出现顺序
            seen: dict[tuple[str, str | None, tuple[str, ...]], int] = {}
            unique_texts = []
            unique_types = []
            unique_protected = []
            orig_to_unique = []
            for text, ct, tokens in zip(texts, cts, protected, strict=True):
                key = (text, ct, tuple(tokens))
                idx = seen.get(key)
                if idx is None:
                    idx = len(unique_texts)
                    seen[key] = idx
                    unique_texts.append(text)
                    unique_types.append(ct)
                    unique_protected.append(list(tokens))
                orig_to_unique.append(idx)

            total_unique = len(unique_texts)
            if total_unique < total_orig:
                saved = total_orig - total_unique
                logger.info(
                    "task=%s 去重: %d -> %d (节省 %d 句, %.1f%%)",
                    task_id,
                    total_orig,
                    total_unique,
                    saved,
                    saved / total_orig * 100,
                )

        if not dialog_mode:
            resolved_types = [resolve_content_type(hint) for hint in unique_types]
            effective_cluster = (
                enable_cluster if enable_cluster is not None else self.settings.cluster_enabled
            )
            units = self._build_units(
                unique_texts, bs, enable_cluster=effective_cluster, content_types=resolved_types
            )

        total_units = len(units)
        options = TranslationOptions(
            project_id=effective_project_id,
            source_lang=source_lang,
            target_lang=target_lang,
            rag_collection=rag_collection,
            enable_rag=enable_rag,
            rag_threshold=rag_threshold,
            rag_top_k=rag_top_k,
            enable_web_search=enable_web_search,
            web_search_dense_threshold=web_search_dense_threshold,
            enable_vision=enable_vision,
            use_tm_exact_match=use_tm_exact_match,
        )

        # Validate the same snapshot that will be used by the workers.
        worker = self
        glossary_digest = None
        if isinstance(self.pipeline, TranslationPipeline):
            worker = BatchProcessor(self.pipeline.for_batch(options), self.settings)
            glossary_digest = worker.pipeline.glossary_digest
        tracker = ProgressTracker(task_id, self.progress_dir)
        state = await tracker.init(
            total=total_orig,
            batch_size=bs,
            total_batches=total_units,
            sources=unique_texts,
            content_types=unique_types,
            units=[list(u.indices) for u in units],
            orig_to_unique=orig_to_unique,
            context={
                **options,
                **dialog_context,
                "glossary_digest": glossary_digest,
                "protected_tokens": unique_protected,
                "dialog_mode": bool(dialog_mode),
                "enable_cluster": effective_cluster,
            },
        )
        # 缺行的批次重跑，失败的批次只替换失败行。
        saved = state["results_by_batch"]
        # 旧版本有些空译文和丢标签的结果也标为成功。复用前按当前规则复核。
        for idx, unit in enumerate(units):
            previous = saved.get(str(idx)) or []
            if len(previous) != len(unit.indices):
                continue
            for row, index in zip(previous, unit.indices, strict=True):
                if row.get("status") == "success" and (
                    (row.get("source") or "").strip() != unique_texts[index].strip()
                    or not valid_translation(row.get("translation"), unique_protected[index])
                ):
                    row["status"] = "error"
        completed = {
            i
            for i in state["completed_indices"]
            if 0 <= i < total_units
            and len(saved.get(str(i)) or []) == len(units[i].indices)
            and all(row.get("status") == "success" for row in saved[str(i)])
        }
        if completed:
            logger.info(
                "task=%s 断点续传：已完成 %d / %d units", task_id, len(completed), total_units
            )

        sem = asyncio.Semaphore(self.max_concurrent)

        async def _run_one_unit(idx: int, unit: WorkUnit) -> None:
            async with sem:
                t0 = time.monotonic()
                sources = [unique_texts[i] for i in unit.indices]
                unit_tokens = [unique_protected[i] for i in unit.indices]
                unit_cts = [resolved_types[i] for i in unit.indices]
                hint = next((ct for ct in unit_cts if ct is not None), None)
                previous = saved.get(str(idx)) or []
                if len(previous) != len(sources):
                    previous = []
                if unit.kind == "group":
                    results = await worker._run_group(
                        sources, protected_tokens=unit_tokens, content_type=hint, **options
                    )
                elif unit.kind == "dialog":
                    results = await worker._run_dialog(
                        sources,
                        protected_tokens=unit_tokens,
                        speakers=unit.speakers or [None] * len(sources),
                        times=unit.times,
                        dialog_id=unit.dialog_id,
                        content_type=hint,
                        **unit.context_fields(),
                        **options,
                    )
                else:
                    results = await worker._run_singles(
                        sources,
                        protected_tokens=unit_tokens,
                        content_types=unit_cts,
                        previous=previous,
                        speakers=unit.speakers,
                        **unit.context_fields(),
                        **options,
                    )
                # Group/dialog prompts need all rows for context. Preserve earlier successes.
                rows = [r.model_dump(mode="json") for r in results]
                for pos, old in enumerate(previous):
                    if old.get("status") == "success":
                        rows[pos] = old
                await tracker.save_batch(idx, rows)
                logger.info(
                    "task=%s unit %d/%d (%s, n=%d) 完成 %.2fs",
                    task_id,
                    idx + 1,
                    total_units,
                    unit.kind,
                    len(sources),
                    time.monotonic() - t0,
                )
                if self.batch_sleep > 0:
                    await asyncio.sleep(self.batch_sleep)

        coros = [_run_one_unit(i, u) for i, u in enumerate(units) if i not in completed]
        if coros:
            await asyncio.gather(*coros)

        ordered_dicts = self._restore_order(
            [u.indices for u in units], tracker.load()["results_by_batch"], orig_to_unique
        )
        results = [TranslationResult(**d) for d in ordered_dicts]
        completed_count = len(results)
        progress_pct = (completed_count / total_orig * 100.0) if total_orig else 100.0

        was_resumed = bool(completed) and len(completed) < total_units
        if completed_count >= total_orig:
            status = "resumed-completed" if was_resumed else "completed"
        else:
            status = "running"

        return BatchTranslateResponse(
            task_id=task_id,
            total=total_orig,
            completed=completed_count,
            results=results,
            progress_pct=round(progress_pct, 2),
            status=status,
        )

    # ---------- 单元构建 ----------

    def _build_units(
        self,
        texts: list[str],
        batch_size: int,
        *,
        enable_cluster: bool = True,
        content_types: list[ContentType | None] | None = None,
    ) -> list[WorkUnit]:
        """对输入做结构聚类，构造调度单元列表。

        - 关闭聚类时退化为旧行为：按 ``batch_size`` 顺序切片，每片一个 single unit
        - 启用聚类时：每个模板组一个 group unit；剩余单句按 ``batch_size`` 切片
        - 输出顺序：先所有 group units，后所有 single units（便于早出一致性结果，
          且任意一种次序都不影响最终按原始索引重排）
        """
        if not texts:
            return []

        if not enable_cluster:
            return [
                WorkUnit(kind="single", indices=list(range(i, min(i + batch_size, len(texts)))))
                for i in range(0, len(texts), batch_size)
            ]

        res = cluster_by_structure(
            texts,
            pair_threshold=self.settings.cluster_pair_threshold,
            min_coverage=self.settings.cluster_min_coverage,
            max_group_size=self.settings.cluster_max_group_size,
        )

        units: list[WorkUnit] = []
        singles = list(res.singletons)
        for group in res.groups:
            # 一个模板只能使用一份风格指南。未标注行仍可沿用组内唯一的已知类型。
            by_type: dict[ContentType | None, list[int]] = {}
            for index in group:
                ct = content_types[index] if content_types else None
                by_type.setdefault(ct, []).append(index)
            if len(by_type.keys() - {None}) <= 1:
                units.append(WorkUnit(kind="group", indices=group))
                continue
            for indices in by_type.values():
                if len(indices) == 1:
                    singles.extend(indices)
                else:
                    units.append(WorkUnit(kind="group", indices=indices))

        singles.sort()
        for start in range(0, len(singles), batch_size):
            units.append(WorkUnit(kind="single", indices=singles[start : start + batch_size]))
        return units

    def _build_dialog_units(
        self,
        texts: list[str],
        dialog_ids: list[str | None],
        speakers: list[str | None],
        times: list[float | None],
        addressees: list[str | None],
        scene_ids: list[str | None],
        relationship_stages: list[str | None],
        scene_tones: list[str | None],
        context_notes: list[str | None],
        *,
        batch_size: int,
        content_types: list[ContentType | None],
    ) -> list[WorkUnit]:
        """按 ``dialog_id`` 聚合并按 ``time`` 排序，构造 dialog units。

        - 有 ``dialog_id`` → 每个 dialog_id 按显式类型冲突处分段；单条 dialog 会由 pipeline
          内部委托给单句翻译，但仍保留人物、关系和场景元数据
        - 多条对话按 ``time`` 升序排列（None 视为
          最早，稳定排序保持原始相对顺序）
        - 无 ``dialog_id`` → 走 single unit，并保留该行可用的上下文字段
        - 输出顺序：dialog units 在前，散句 single units 在后
        """
        if not texts:
            return []

        grouped: dict[str, list[int]] = {}
        first_seen_order: list[str] = []
        orphans: list[int] = []
        for i, did in enumerate(dialog_ids):
            key = str(did).strip() if did is not None else ""
            if not key:
                orphans.append(i)
                continue
            if key not in grouped:
                grouped[key] = []
                first_seen_order.append(key)
            grouped[key].append(i)

        units: list[WorkUnit] = []
        for did in first_seen_order:
            idxs = grouped[did]
            idxs_sorted = sorted(
                idxs,
                key=lambda i: (
                    0 if times[i] is None else 1,
                    times[i] if times[i] is not None else 0.0,
                    i,
                ),
            )
            # 同一提示词只能选一种风格。按时间顺序切段，不把间隔的台词拼成一段。
            segments: list[list[int]] = [[]]
            current_type = None
            for index in idxs_sorted:
                hint = content_types[index]
                if hint is not None and current_type is not None and hint != current_type:
                    segments.append([])
                segments[-1].append(index)
                current_type = hint or current_type
            for segment in segments:
                units.append(
                    WorkUnit(
                        kind="dialog",
                        indices=segment,
                        speakers=[speakers[i] for i in segment],
                        times=[times[i] for i in segment],
                        dialog_id=did,
                        addressees=[addressees[i] for i in segment],
                        scene_ids=[scene_ids[i] for i in segment],
                        relationship_stages=[relationship_stages[i] for i in segment],
                        scene_tones=[scene_tones[i] for i in segment],
                        context_notes=[context_notes[i] for i in segment],
                    )
                )

        # 散句按原始顺序切片成 single units
        orphans.sort()
        for start in range(0, len(orphans), batch_size):
            chunk = orphans[start : start + batch_size]
            units.append(
                WorkUnit(
                    kind="single",
                    indices=chunk,
                    speakers=[speakers[i] for i in chunk],
                    addressees=[addressees[i] for i in chunk],
                    scene_ids=[scene_ids[i] for i in chunk],
                    relationship_stages=[relationship_stages[i] for i in chunk],
                    scene_tones=[scene_tones[i] for i in chunk],
                    context_notes=[context_notes[i] for i in chunk],
                )
            )
        return units

    # ---------- 单元执行 ----------

    @staticmethod
    def _failure(source: str, exc: Exception, code: str = "AI_FAIL") -> TranslationResult:
        return TranslationResult(
            source=source,
            translation=f"[ERROR: {code}] {source}",
            status="error",
            error_msg=str(exc),
        )

    async def _run_group(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]],
        content_type: ContentType | None = None,
        **options: Unpack[TranslationOptions],
    ) -> list[TranslationResult]:
        try:
            results = await self.pipeline.translate_group(
                sources,
                protected_tokens=protected_tokens,
                content_type=content_type,
                **options,
            )
            if len(results) != len(sources):
                raise ValueError("整组译文数量与原文不一致")
            return results
        except Exception as exc:
            logger.exception("整组翻译失败")
            return [self._failure(s, exc) for s in sources]

    async def _run_dialog(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]],
        speakers: list[str | None],
        times: list[float | None] | None,
        dialog_id: str | None,
        content_type: ContentType | None = None,
        **options: Unpack[_DialogOptions],
    ) -> list[TranslationResult]:
        try:
            results = await self.pipeline.translate_dialog(
                sources,
                speakers,
                protected_tokens=protected_tokens,
                dialog_id=dialog_id,
                times=times,
                content_type=content_type,
                **options,
            )
            if len(results) != len(sources):
                raise ValueError("对话译文数量与原文不一致")
            return results
        except Exception as exc:
            logger.exception("对话翻译失败 dialog_id=%s", dialog_id)
            return [self._failure(s, exc, "DIALOG_FAIL") for s in sources]

    async def _run_singles(
        self,
        sources: list[str],
        *,
        protected_tokens: list[list[str]],
        content_types: list[ContentType | None],
        previous: list[dict],
        speakers: list[str | None] | None = None,
        addressees: list[str | None] | None = None,
        scene_ids: list[str | None] | None = None,
        relationship_stages: list[str | None] | None = None,
        scene_tones: list[str | None] | None = None,
        context_notes: list[str | None] | None = None,
        **options: Unpack[TranslationOptions],
    ) -> list[TranslationResult]:
        context = {
            "speaker": speakers,
            "addressee": addressees,
            "scene_id": scene_ids,
            "relationship_stage": relationship_stages,
            "scene_tone": scene_tones,
            "context_note": context_notes,
        }
        results = []
        for i, source in enumerate(sources):
            if previous and previous[i].get("status") == "success":
                results.append(TranslationResult.model_validate(previous[i]))
                continue
            try:
                row_context = {
                    key: values[i]
                    for key, values in context.items()
                    if values is not None and values[i] is not None
                }
                result = await self.pipeline.translate_single(
                    source,
                    protected_tokens=protected_tokens[i],
                    content_type=content_types[i],
                    **row_context,
                    **options,
                )
            except Exception as exc:
                logger.exception("单句翻译失败")
                result = self._failure(source, exc)
            results.append(result)
        return results

    @staticmethod
    def _restore_order(
        units: list[list[int]],
        results_by_batch: dict[str, list[dict]],
        orig_to_unique: list[int],
    ) -> list[dict]:
        """先按唯一行索引定位，再按原始行展开，最后跳过未完成的位置。"""
        by_index = {}
        for unit_index, indices in enumerate(units):
            rows = results_by_batch.get(str(unit_index))
            if rows and len(rows) == len(indices):
                by_index.update(zip(indices, rows, strict=True))
        return [by_index[i] for i in orig_to_unique if i in by_index]

    # ---------- 查询 ----------

    def get_task_status(self, task_id: str) -> BatchTranslateResponse | None:
        """读取已落盘的任务状态（HTTP GET 用）。任务不存在返回 None。

        若进度文件包含 ``units`` 映射（聚类后任务），按原始输入顺序还原结果；
        老格式（无 units，逐批等于顺序切片）退化为按 batch_index 顺序返回。

        若进度文件包含 ``orig_to_unique``（去重后任务），先还原 unique 结果再做 fan-out。
        """
        tracker = ProgressTracker(task_id, self.progress_dir)
        if not tracker.file_path.exists():
            return None
        state = tracker.load()
        total = int(state.get("total") or 0)

        units_meta: list[list[int]] = state.get("units") or []
        results_by_batch = state.get("results_by_batch") or {}

        if units_meta:
            mapping = state.get("orig_to_unique") or list(range(total))
            ordered_dicts = self._restore_order(units_meta, results_by_batch, mapping)
        else:
            ordered_dicts = tracker.collect_results(state)

        results = [TranslationResult(**d) for d in ordered_dicts]
        completed_count = len(results)
        progress_pct = (completed_count / total * 100.0) if total else 0.0
        status = "completed" if total and completed_count >= total else "running"
        return BatchTranslateResponse(
            task_id=task_id,
            total=total,
            completed=completed_count,
            results=results,
            progress_pct=round(progress_pct, 2),
            status=status,
        )


__all__ = ["BatchProcessor", "WorkUnit"]
