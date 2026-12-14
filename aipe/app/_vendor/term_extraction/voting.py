"""Deterministic vote aggregation over stable source rows."""

from collections import defaultdict

from app._vendor.term_extraction.responses import (
    PipelineIncompleteError,
    ResponseValidationError,
    validate_terms,
)
from app._vendor.term_extraction.source_records import (
    literal_source_match,
    normalized,
    select_record,
    text_span,
)


def _term_from_item(item):
    return (item.get("term") or item.get("source_term") or item.get("zh_term") or "").strip()


def _source_index_record(value, records):
    if type(value) is not int and not isinstance(value, str):
        return None
    try:
        index = int(value)
    except (TypeError, ValueError):
        return None
    return records[index] if 0 <= index < len(records) else None


def bind_workbench_source(item, term, records, by_id):
    """Bind indexed replies strictly, preserving unique-row repair for legacy replies."""
    locators = [item[key] for key in ("row_id", "source_row_id") if key in item]
    if "source_index" in item:
        record = _source_index_record(item["source_index"], records)
        if (record is not None and item.get("source_quote") == term
                and all(locator == record.row_id for locator in locators)
                and literal_source_match(term, record.source)):
            return record, True
        return None, False

    if item.get("source_quote", term) != term or any(
        not isinstance(locator, str) or locator != locators[0] for locator in locators
    ):
        return None, False
    record = by_id.get(locators[0]) if locators else None
    if record is not None and literal_source_match(term, record.source):
        return record, True
    matches = [record for record in records if literal_source_match(term, record.source)]
    return (matches[0], False) if len(matches) == 1 else (None, False)


def _record_matches(item, record):
    """Require literal evidence in one source cell before binding a term."""
    term = _term_from_item(item)
    if not text_span(term, record.source):
        return False
    quote = (item.get("source_quote") or "").strip()
    if quote and (not text_span(quote, record.source) or not text_span(term, quote)):
        return False
    return True


def _unambiguous_record(term, records, source_quote=""):
    """Find a deterministic row using only exact source spans."""
    matches = [
        record for record in records
        if text_span(term, record.source)
        and (not source_quote or text_span(source_quote, record.source))
    ]
    exact_rows = [record for record in matches if normalized(record.source) == normalized(term)]
    if len(exact_rows) == 1:
        return exact_rows[0]
    return matches[0] if len(matches) == 1 else None


def _resolve_record(item, records, repair_rows=False):
    """Resolve new source_index/source_quote output and legacy row_id output."""
    term = _term_from_item(item)
    row_id = item.get("row_id") or item.get("source_row_id")
    source_index = item.get("source_index")
    indexed = _source_index_record(source_index, records) if source_index is not None else None
    record = None
    if row_id:
        record = select_record({"term": term, "row_id": row_id}, records)
        if record is not None and not _record_matches(item, record):
            record = None
    if record is None and indexed is not None and _record_matches(item, indexed):
        record = indexed
    if record is None and repair_rows and (not row_id or row_id in {r.row_id for r in records}):
        record = _unambiguous_record(term, records, (item.get("source_quote") or "").strip())
    return record, row_id, source_index


def normalize_response_terms(response, records, repair_rows=False, drop_unmatched=False):
    """Normalize model terms against source rows before vote aggregation.

    The model is not trusted to bind a term to a row. With ``repair_rows`` the
    row_id is corrected only when the exact source span identifies one row. With
    ``drop_unmatched`` terms that cannot be grounded are removed; this keeps the
    pipeline moving while preserving the invariant that every retained term is
    a literal source span.
    """
    parsed = validate_terms(response.get("extracted_terms"))
    kept, repairs, dropped = [], [], []
    known_rows = {record.row_id for record in records}
    for item in parsed["terms"]:
        term = _term_from_item(item)
        record, row_id, source_index = _resolve_record(item, records, repair_rows=repair_rows)
        indexed = _source_index_record(source_index, records) if source_index is not None else None
        index_repaired = (
            record is not None and source_index is not None
            and (indexed is None or indexed.row_id != record.row_id)
        )
        if record is not None and ((row_id and record.row_id != row_id) or index_repaired):
            item = {**item, "row_id": record.row_id}
            repairs.append((term, row_id or f"source_index={source_index}", record.row_id))
        if record is None:
            if drop_unmatched and (not row_id or row_id in known_rows):
                dropped.append((term, row_id or ""))
                continue
            if not row_id and source_index is None:
                raise ResponseValidationError("提取响应缺少 source_index/source_quote，无法核对来源行")
            raise ResponseValidationError(f"{response.get('custom_id', '')}: 术语未命中指定来源行")
        if not item.get("row_id"):
            item = {**item, "row_id": record.row_id}
        kept.append(item)
    parsed = {**parsed, "terms": kept}
    response["extracted_terms"] = parsed
    if repairs:
        response["row_repairs"] = repairs
    if dropped:
        response["row_drops"] = dropped
    return response


def ensure_complete(raw_votes, expected_chunks):
    failures = []
    if len(raw_votes) != 3:
        failures.append("缺少投票轮次")
    for vote, responses in enumerate(raw_votes):
        if len(responses) != expected_chunks:
            failures.append(f"v{vote}: 响应数量不完整")
        for response in responses:
            label = response.get("custom_id", f"v{vote}")
            if response.get("error"):
                failures.append(f"{label}: {response['error']}")
            else:
                try:
                    validate_terms(response.get("extracted_terms"))
                except ResponseValidationError as exc:
                    failures.append(f"{label}: {exc}")
        identifiers = [r.get("source_file") for r in responses if r.get("source_file")]
        if len(identifiers) != len(set(identifiers)):
            failures.append(f"v{vote}: 重复 chunk 响应")
    if failures:
        raise PipelineIncompleteError("提取", failures)


def collect_llm_votes(raw_votes, records_by_chunk=None, repair_rows=False, drop_unmatched=False):
    votes = []
    for vote_id, responses in enumerate(raw_votes):
        for i, response in enumerate(responses):
            terms = validate_terms(response.get("extracted_terms"))["terms"]
            previous_vote_count = len(votes)
            for item in terms:
                candidate = {
                    "term": _term_from_item(item),
                    "category": item.get("category", "").strip(),
                    "target_term": (item.get("target_term") or item.get("eng_term") or "").strip(),
                    "_vote": vote_id,
                }
                if item.get("row_id"):
                    candidate["row_id"] = item["row_id"]
                if records_by_chunk:
                    records = records_by_chunk.get(response.get("source_file"))
                    if records is None and response.get("source_file"):
                        raise ResponseValidationError("响应的 chunk 标识不属于本批请求")
                    if records is None:
                        records = list(records_by_chunk.values())[i]
                    record, row_id, source_index = _resolve_record(item, records, repair_rows=repair_rows)
                    if record is None and drop_unmatched and (not row_id or row_id in {r.row_id for r in records}):
                        continue
                    if record is None:
                        if not row_id and source_index is None:
                            raise ResponseValidationError("提取响应缺少 source_index/source_quote，无法核对来源行")
                        raise ResponseValidationError(f"{response.get('custom_id', '')}: 术语未命中指定来源行")
                    candidate["row_id"] = record.row_id
                votes.append(candidate)
            if len(votes) == previous_vote_count and (terms or response.get("row_drops")):
                raise ResponseValidationError("提取结果中的术语均无法对应原文")
    return votes


def pick_category(counts, allowed):
    valid = {category: count for category, count in counts.items() if category in allowed}
    return max((valid or counts), key=lambda c: ((valid or counts)[c], c), default="")


def count_llm_votes(votes, allowed_categories=None):
    groups = defaultdict(list)
    for vote in votes:
        groups[(vote["term"].casefold(), vote.get("row_id", ""))].append(vote)
    result = []
    for _, items in sorted(groups.items()):
        supported = {item["_vote"] for item in items}
        if len(supported) < 3:
            continue
        categories, targets = defaultdict(set), defaultdict(set)
        for item in items:
            if item.get("category"):
                categories[item["category"]].add(item["_vote"])
            if item.get("target_term"):
                targets[item["target_term"]].add(item["_vote"])
        out = {
            "term": min(item["term"] for item in items),
            "category": pick_category({c: len(v) for c, v in categories.items()}, set(allowed_categories or [])),
        }
        if targets:
            out["target_term"] = max(targets, key=lambda t: (len(targets[t]), t))
        if items[0].get("row_id"):
            out["row_id"] = items[0]["row_id"]
            out["vote_count"] = len(supported)
        if len(targets) > 1:
            out["note"] = "投票返回不同译文，待核：" + " / ".join(sorted(targets))
        result.append(out)
    return result


def consolidate_terms(terms):
    merged = {}
    by_name = defaultdict(set)
    for term in terms:
        key = (term["term"].casefold(), term.get("category", ""), term.get("target_term", "").casefold())
        by_name[key[0]].add(key)
        if key not in merged:
            merged[key] = dict(term)
        else:
            previous = merged[key].get("source_occurrences", [])
            known = {item["row_id"] for item in previous}
            occurrences = previous + [item for item in term.get("source_occurrences", []) if item["row_id"] not in known]
            notes = "; ".join(dict.fromkeys(filter(None, [merged[key].get("note"), term.get("note")])))
            if term.get("source_is_exact") and not merged[key].get("source_is_exact"):
                merged[key] = dict(term)
            merged[key]["source_occurrences"] = occurrences
            if notes:
                merged[key]["note"] = notes
    for key, term in merged.items():
        if len(by_name[key[0]]) > 1:
            term["note"] = "; ".join(filter(None, [term.get("note"), "同形术语存在分类或译文冲突，分项保留待核"]))
    return list(merged.values())
