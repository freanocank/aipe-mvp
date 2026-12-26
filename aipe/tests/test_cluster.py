"""结构聚类单测：n-gram Jaccard 聚类 + 公共前后缀覆盖率验证。"""

from __future__ import annotations

from app.utils.cluster import (
    affix_coverage_ratio,
    char_ngrams,
    cluster_by_structure,
    common_prefix_len,
    common_suffix_len,
    common_template_repr,
    jaccard,
)


def test_char_ngrams_basic():
    assert char_ngrams("abcd", n=3) == {"abc", "bcd"}
    # 短于 n 的串返回单元素集合
    assert char_ngrams("ab", n=3) == {"ab"}
    # 空 / 空白
    assert char_ngrams("") == set()
    assert char_ngrams("   ") == set()


def test_jaccard_edge_cases():
    assert jaccard(set(), set()) == 0.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0
    assert jaccard({"a", "b"}, {"a", "c"}) == 1 / 3


def test_affix_coverage_event_pattern():
    """活动【X】获取 模式：前缀 3 + 后缀 3 / 10 = 60%"""
    strs = [
        "活动【柿业有成】获取",
        "活动【燕衔嘉礼】获取",
        "活动【聆音响岁】获取",
        "活动【踏岳寻珍】获取",
    ]
    assert common_prefix_len(strs) == 3  # "活动【"
    assert common_suffix_len(strs) == 3  # "】获取"
    assert abs(affix_coverage_ratio(strs) - 0.6) < 1e-9


def test_affix_coverage_no_slot_marker():
    """无固定槽位标记，仅靠前缀+后缀也能识别"""
    strs = [
        "完成天赋·首领中青挑战任务获得",
        "完成天赋·首领中打更人挑战任务获得",
        "完成天赋·首领中柏楚玉挑战任务获得",
        "完成天赋·首领中司南剑客挑战任务获得",
    ]
    assert common_prefix_len(strs) == 8  # "完成天赋·首领中"
    assert common_suffix_len(strs) == 6  # "挑战任务获得"
    assert affix_coverage_ratio(strs) > 0.7


def test_affix_coverage_unrelated_returns_zero():
    strs = ["我去打架了", "明天会下雨吗", "完全不同的句子"]
    assert affix_coverage_ratio(strs) == 0.0


def test_affix_overlap_does_not_double_count():
    """前后缀加起来超过最短串长度时，应避免重叠双算。"""
    strs = ["abc", "abc", "abc"]
    # 前缀=3, 后缀=3, 但句子只有 3 char。覆盖率应为 1.0 而不是 2.0。
    assert affix_coverage_ratio(strs) == 1.0


def test_cluster_event_pattern():
    texts = [
        "活动【柿业有成】获取",
        "活动【燕衔嘉礼】获取",
        "活动【聆音响岁】获取",
        "活动【踏岳寻珍】获取",
        "完全无关的另一句话",
    ]
    res = cluster_by_structure(texts)
    assert len(res.groups) == 1
    assert res.groups[0] == [0, 1, 2, 3]
    assert res.singletons == [4]


def test_cluster_boss_challenge_pattern():
    texts = [
        "完成天赋·首领中青挑战任务获得",
        "完成天赋·首领中打更人挑战任务获得",
        "完成天赋·首领中柏楚玉挑战任务获得",
        "完成天赋·首领中司南剑客挑战任务获得",
    ]
    res = cluster_by_structure(texts)
    assert len(res.groups) == 1
    assert res.groups[0] == [0, 1, 2, 3]
    assert res.singletons == []


def test_cluster_two_independent_groups():
    texts = [
        "活动【A】获取",
        "活动【B】获取",
        "完成天赋·首领中X挑战任务获得",
        "完成天赋·首领中Y挑战任务获得",
    ]
    res = cluster_by_structure(texts)
    assert len(res.groups) == 2
    # 按首成员索引排序，确定可重现
    assert res.groups[0] == [0, 1]
    assert res.groups[1] == [2, 3]


def test_cluster_max_group_size_splits():
    texts = [f"活动【item{i:02d}】获取" for i in range(12)]
    res = cluster_by_structure(texts, max_group_size=5)
    assert len(res.groups) == 3
    assert [len(g) for g in res.groups] == [5, 5, 2]
    # 切片保留原始顺序
    assert res.groups[0] == [0, 1, 2, 3, 4]
    assert res.groups[1] == [5, 6, 7, 8, 9]
    assert res.groups[2] == [10, 11]


def test_cluster_all_singletons_when_no_pattern():
    texts = ["第一种说法", "另外一种内容", "完全不同的东西"]
    res = cluster_by_structure(texts)
    assert res.groups == []
    assert sorted(res.singletons) == [0, 1, 2]


def test_cluster_empty_input():
    assert cluster_by_structure([]).groups == []
    assert cluster_by_structure([]).singletons == []


def test_cluster_single_input():
    res = cluster_by_structure(["只有这一句"])
    assert res.groups == []
    assert res.singletons == [0]


def test_cluster_min_coverage_rejects_false_positives():
    """min_coverage 提高时，前后缀骨架不够强的句对应被拦截。"""
    texts = [
        # 前缀公共 5 字 "前后都不同" + 后缀公共 3 字 "在那边"/"在这里" 不同
        "前后都不同我去打架了在那边",
        "前后都不同他去看书时在这里",
    ]
    # pair_threshold 较低能合并，但提高 min_coverage 后整组覆盖率不够
    res = cluster_by_structure(texts, pair_threshold=0.3, min_coverage=0.9)
    assert res.groups == []
    assert sorted(res.singletons) == [0, 1]


def test_common_template_repr_event_pattern():
    strs = ["活动【A】获取", "活动【B】获取"]
    assert common_template_repr(strs) == "活动【…】获取"


def test_common_template_repr_no_affix_returns_empty():
    assert common_template_repr(["甲乙丙", "戊己庚"]) == ""


def _brute_force_clusters(texts, threshold, coverage, max_size):
    """Independent definition: graph components of all qualifying pairs."""
    stripped = [text.strip() for text in texts]
    remaining = set(range(len(texts)))
    groups, singles = [], []
    while remaining:
        first = min(remaining)
        remaining.remove(first)
        component = [first]
        for i in component:
            a = stripped[i]
            if not a:
                continue
            for j in sorted(remaining):
                b = stripped[j]
                if b and affix_coverage_ratio([a, b]) >= threshold:
                    component.append(j)
                    remaining.remove(j)
        component.sort()
        values = [stripped[i] for i in component]
        if len(component) == 1 or affix_coverage_ratio(values) < coverage:
            singles.extend(component)
        else:
            groups.extend(component[i:i + max_size] for i in range(0, len(component), max_size))
    return groups, sorted(singles)


def test_cluster_agrees_with_all_pairs_across_lengths_thresholds_and_duplicates():
    import random

    rng = random.Random(1974)
    fixed = ["", " ", "a", "ab", "abb", " a ", "首x尾", "首abcd尾", "a" * 14 + "X" * 86,
             "a" * 14 + "Y" * 86, "🙂火", "火🙂", "火" * 520, "火" * 510 + "冰"]
    for ratio in (0, 0.01, 0.14, 0.3, 0.4, 0.5, 0.67, 0.95, 1, 1.1):
        texts = fixed + [
            rng.choice(["a", "领取", "甲"])*rng.randrange(4)
            + "".join(rng.choices("a乙x🙂", k=rng.randrange(1, 12)))
            + rng.choice(["ab", "领取", "甲", "🙂"]) * rng.randrange(4)
            for _ in range(92)
        ]
        rng.shuffle(texts)
        for coverage in (0, 0.5):
            expected = _brute_force_clusters(texts, ratio, coverage, 7)
            actual = cluster_by_structure(texts, pair_threshold=ratio, min_coverage=coverage, max_group_size=7)
            assert (actual.groups, actual.singletons) == expected


def test_large_clusters_do_not_compare_every_pair(monkeypatch):
    from app.utils import cluster

    original = cluster._pairwise_affix_similarity
    comparisons = 0

    def counted(*args):
        nonlocal comparisons
        comparisons += 1
        return original(*args)

    monkeypatch.setattr(cluster, "_pairwise_affix_similarity", counted)
    texts = [f"任务奖励【{i:04d}】领取" for i in range(600)]
    texts.extend(chr(0x4e00 + i) * 12 for i in range(300))
    result = cluster_by_structure(texts, max_group_size=10)
    assert len(result.groups) == 60
    assert result.singletons == list(range(600, 900))
    assert comparisons < len(texts) * 20


def test_cluster_rejects_nonpositive_chunk_limit_instead_of_losing_rows():
    import pytest

    for value in (0, -1):
        with pytest.raises(ValueError, match="max_group_size"):
            cluster_by_structure(["领取甲", "领取乙"], max_group_size=value)


def test_long_and_mixed_length_rows_use_both_halves_of_the_affix_index():
    import random

    rng = random.Random(404)
    samples = []
    for length in (37, 51, 57, 100, 137):
        for left in (0, 1, length // 4, length // 2):
            right = (length + 1) // 2 - left
            key = "".join(rng.choices("风花雪月", k=length))
            samples.extend(
                key[:left] + rng.choice("ABC") * width + key[-right:]
                for width in (length // 2 - 1, length // 2, length // 2 + 1)
            )
    samples += [("全服奖励" * 25) + str(i) + "尾巴" for i in range(40)]
    for threshold in (0.14, 0.4, 0.5, 0.51, 0.9):
        actual = cluster_by_structure(samples, pair_threshold=threshold, min_coverage=0, max_group_size=9)
        assert (actual.groups, actual.singletons) == _brute_force_clusters(samples, threshold, 0, 9)


def test_unique_long_rows_do_not_require_a_quadratic_scan(monkeypatch):
    from app.utils import cluster

    original = cluster._pairwise_affix_similarity
    comparisons = 0

    def counted(*args):
        nonlocal comparisons
        comparisons += 1
        return original(*args)

    monkeypatch.setattr(cluster, "_pairwise_affix_similarity", counted)
    rows = [chr(0x4e00 + i) * (200 + i) for i in range(400)]
    assert cluster_by_structure(rows).singletons == list(range(len(rows)))
    assert comparisons < len(rows) * 10
