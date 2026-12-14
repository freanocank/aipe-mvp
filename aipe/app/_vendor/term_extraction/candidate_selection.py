"""Apply opt-in Chinese profile rules to grounded proposals before voting."""

import re
from functools import lru_cache


@lru_cache(maxsize=4096)
def _is_verb(term: str) -> bool:
    from jieba import posseg

    tokens = list(posseg.cut(term, HMM=False))
    return len(tokens) == 1 and tokens[0].flag in {"v", "vd", "vg", "vi"}


def select_candidates(items, rows, profile, source_language):
    """Keep raw responses for audit. Only accepted proposals count as votes."""
    rules = profile.get("candidate_selection") or {}
    if source_language not in {"zh", "zh-Hans"} or rules.get("prefer_nouns_and_adjectives") is not True:
        return items

    actions = set(rules.get("standalone_action_terms", []))
    verb_categories = set(rules.get("verb_filter_categories", []))
    by_id = {row.row_id: row for row in rows}
    selected = []
    for item in items:
        term = item["term"]
        # Match the entire proposal. Never truncate or synthesize a longer term.
        if term in actions:
            continue
        if (item.get("category") in verb_categories
                and re.fullmatch(r"[\u3400-\u9fff]{1,3}", term) and _is_verb(term)):
            row = by_id[item["row_id"]]
            group = getattr(row, "resource_group", "")
            title = row.source.strip() == term and re.fullmatch(
                r"(?:[A-Za-z]+Card|Characteristic[A-Z]{0,2}|Fantasy)\d+", group
            )
            if not title and not any(mark in row.source for mark in (
                f"【{term}】", f"技能「{term}」", f"卡牌「{term}」",
            )):
                continue
        selected.append(item)
    return selected
