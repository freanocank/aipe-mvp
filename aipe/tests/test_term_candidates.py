"""AI 多候选术语按语境取舍（MVP 2.0 T4）。

会议原话："提示词得改成让他判断选择最适合语境的译法，当出现多个术语的时候
让 AI 大模型自己判断最合适的译法"。

前提是候选必须真的送得到模型面前——而原实现在 ``load`` 阶段就按 source 去重、
只保留一条，模型永远看不到第二个选择。这里锁定"全部下发 + 明确要求按语境择一"。
"""

from __future__ import annotations

from app.services.terminology_service import TerminologyService
from app.services.translation_prompts import _format_term_section


def _service(*entries) -> TerminologyService:
    svc = TerminologyService()
    svc.load(list(entries))
    return svc


def test_same_source_keeps_every_candidate():
    svc = _service(
        {"source": "月", "target": "Moon", "table": "通用库"},
        {"source": "月", "target": "Luna", "table": "道具库"},
    )

    targets = {entry.target for entry in svc.find_matches("月色很美")}
    assert targets == {"Moon", "Luna"}


def test_matches_carry_their_source_table():
    svc = _service(
        {"source": "月", "target": "Moon", "table": "通用库"},
        {"source": "月", "target": "Luna", "table": "道具库"},
    )

    tables = {entry.table for entry in svc.find_matches("月色很美")}
    assert tables == {"通用库", "道具库"}


def test_unmatched_source_yields_nothing():
    svc = _service({"source": "月", "target": "Moon"})
    assert svc.find_matches("完全无关的句子") == []


def test_longest_term_still_wins_at_the_same_start():
    """多候选不能破坏既有的"最长优先、不重叠"契约。"""

    svc = _service(
        {"source": "明月", "target": "Bright Moon"},
        {"source": "明", "target": "Bright"},
    )

    assert [entry.target for entry in svc.find_matches("明月当空")] == ["Bright Moon"]
    assert [entry.target for entry in svc.find_matches("明日开启")] == ["Bright"]


def test_prompt_lists_candidates_and_asks_for_contextual_choice():
    svc = _service(
        {"source": "月", "target": "Moon", "table": "通用库"},
        {"source": "月", "target": "Luna", "table": "道具库"},
    )

    section = _format_term_section(svc.find_matches("月色很美"))

    assert '"Moon"' in section and '"Luna"' in section
    # 来源表也给人/模型看得到，便于解释取舍。
    assert "[通用库]" in section and "[道具库]" in section
    assert "按当前语境选最合适的一个" in section


def test_single_candidate_renders_without_the_multi_candidate_note():
    svc = _service({"source": "月", "target": "Moon"})

    section = _format_term_section(svc.find_matches("月色很美"))

    assert section == '- 「月」 → "Moon"'
    assert "多个候选译法" not in section


def test_duplicate_count_still_reports_the_reconciliation_number():
    """多候选保留后，"重复条数"仍是乔敏对账导入行数要看的数字。"""

    svc = _service(
        {"source": "月", "target": "Moon"},
        {"source": "月", "target": "Luna"},
    )

    assert svc.duplicate_count == 1
    assert len(svc.to_entries()) == 1


def test_case_variants_with_different_contexts_are_not_spelling_duplicates():
    svc = _service(
        {"source": "Ice", "target": "冰", "category": "元素"},
        {"source": "ICE", "target": "艾斯", "category": "人名"},
    )
    matches = svc.find_matches("ice")
    assert {item.target for item in matches} == {"艾斯", "冰"}
    assert _format_term_section(matches).count("按当前语境选最合适的一个") == 1
