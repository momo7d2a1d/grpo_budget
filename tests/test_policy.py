"""选题 A 与追加 B 的离线测试（M3，文档 07 节）。

重点是把文档要求的两条手算路径逐条复算：
- 补采：甲历史 2/4、乙 4/4，关探索选甲；甲本轮首批 0/4、追加 1/4 → 1/8；
  累计 3/12、recent 变 0；乙和跳过的第二对都不得更新；这一块共消耗 8 份。
- 换题：甲上次和本轮首批都全错 → 不追加，换到丙并通过 2 份；
  甲 0/4、丙 2/4，两个独立的四份组；这一块同样消耗 8 份。
"""

from __future__ import annotations

import random

import pytest

from budget.policy import (
    APPEND_REASON_ALL_WRONG_AGAIN,
    APPEND_REASON_HAS_PASS,
    APPEND_REASON_YES,
    BLOCK_SIZE,
    MODE_CUMULATIVE,
    MODE_FIXED,
    SELECT_REASON_EXPLOIT,
    SELECT_REASON_EXPLORE,
    SELECT_REASON_TIE,
    PolicyError,
    TaskHistory,
    choose_from_pair,
    difficulty_score,
    draw_candidates,
    should_append,
    topic_score,
    update_append,
    update_first_batch,
)


# ---------------------------------------------------------------------------
# 打分
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "passed, attempts, expected",
    [
        (2, 4, 0.5),      # 一半一半：最高分
        (4, 4, 0.0),      # 全对得 0 分
        (0, 4, 0.0),      # 全错得 0 分
        (1, 8, 0.125),    # 补采后 1/8
        (3, 12, 0.25),    # 补采后 3/12
        (3, 8, 0.375),
        (1, 4, 0.25),     # 对称：25% 与 75% 得分相同
        (3, 4, 0.25),
    ],
)
def test_topic_score_matches_hand_values(passed, attempts, expected):
    assert topic_score(passed, attempts) == pytest.approx(expected)


def test_topic_score_rejects_bad_inputs():
    with pytest.raises(ValueError):
        topic_score(0, 0)
    with pytest.raises(ValueError):
        topic_score(5, 4)


def test_difficulty_score_cumulative_vs_fixed():
    # 累计 3/12 → 0.25；初次 2/4 → 0.5：固定难度只看 initial / 4
    h = TaskHistory(initial=2, recent=0, passed=3, attempts=12)
    assert difficulty_score(h, MODE_CUMULATIVE) == pytest.approx(3 / 12)
    assert difficulty_score(h, MODE_FIXED) == pytest.approx(2 / 4)
    with pytest.raises(PolicyError):
        difficulty_score(h, "unknown_mode")


# ---------------------------------------------------------------------------
# choose_from_pair：利用 / 探索 / 平局 / 固定难度
# ---------------------------------------------------------------------------


def test_choose_exploits_higher_score_when_explore_off():
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4),
               2: TaskHistory(initial=4, recent=4, passed=4, attempts=4)}
    sel = choose_from_pair(
        (1, 2), history, MODE_CUMULATIVE,
        explore_rng=random.Random(0), tie_rng=random.Random(0), explore_rate=0.0,
    )
    assert sel.task_id == 1
    assert sel.reason == SELECT_REASON_EXPLOIT
    assert sel.score == pytest.approx(0.5)


def test_explore_rate_one_always_takes_explore_branch():
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4),
               2: TaskHistory(initial=4, recent=4, passed=4, attempts=4)}
    choices = set()
    for seed in range(20):
        sel = choose_from_pair(
            (1, 2), history, MODE_CUMULATIVE,
            explore_rng=random.Random(seed), tie_rng=random.Random(0), explore_rate=1.0,
        )
        assert sel.reason == SELECT_REASON_EXPLORE
        choices.add(sel.task_id)
    # 探索会选中低分题（2 得分 0），也会选中高分题（1 得分 0.5）
    assert choices == {1, 2}


def test_explore_rate_is_about_twenty_percent():
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4),
               2: TaskHistory(initial=4, recent=4, passed=4, attempts=4)}
    explore_rng = random.Random(1224)
    tie_rng = random.Random(1224)
    n = 2000
    explores = sum(
        choose_from_pair((1, 2), history, explore_rng=explore_rng, tie_rng=tie_rng).reason
        == SELECT_REASON_EXPLORE
        for _ in range(n)
    )
    assert 0.17 < explores / n < 0.23


def test_tie_uses_tie_stream_and_is_reproducible():
    # 2/4 与 6/12 的累计得分都是 0.5 → 平局，由 tie_rng 决定
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4),
               2: TaskHistory(initial=4, recent=2, passed=6, attempts=12)}
    assert difficulty_score(history[1]) == difficulty_score(history[2]) == 0.5

    kwargs = dict(explore_rng=random.Random(0), explore_rate=0.0)
    a = choose_from_pair((1, 2), history, tie_rng=random.Random(1), **kwargs)
    b = choose_from_pair((1, 2), history, tie_rng=random.Random(1), **kwargs)
    assert a.reason == SELECT_REASON_TIE
    assert a.task_id == b.task_id  # 同种子可复现
    # Random(1) 首个值 0.134 < 0.5 → 选 pair[0]；Random(0) 首个值 0.844 → 选 pair[1]
    c = choose_from_pair((1, 2), history, tie_rng=random.Random(0), **kwargs)
    assert a.task_id == 1
    assert c.task_id == 2


def test_fixed_mode_uses_initial_and_cumulative_uses_passed_over_attempts():
    # 题 1：初次 4/4（固定难度 0 分），累计 4/8 = 0.5（累计 0.5 分）
    # 题 2：初次 2/4（固定难度 0.5 分），累计 2/8 = 0.25（累计 0.25 分）
    history = {1: TaskHistory(initial=4, recent=0, passed=4, attempts=8),
               2: TaskHistory(initial=2, recent=0, passed=2, attempts=8)}
    kwargs = dict(explore_rng=random.Random(0), tie_rng=random.Random(0), explore_rate=0.0)
    assert choose_from_pair((1, 2), history, MODE_FIXED, **kwargs).task_id == 2
    assert choose_from_pair((1, 2), history, MODE_CUMULATIVE, **kwargs).task_id == 1


def test_choose_requires_history_for_both_candidates():
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4)}
    with pytest.raises(PolicyError, match="历史缺失"):
        choose_from_pair(
            (1, 9), history,
            explore_rng=random.Random(0), tie_rng=random.Random(0), explore_rate=0.0,
        )


def test_choose_rejects_bad_pair_and_rate():
    history = {1: TaskHistory(initial=2, recent=2, passed=2, attempts=4)}
    with pytest.raises(PolicyError):
        choose_from_pair((1, 1), history, explore_rng=random.Random(0), tie_rng=random.Random(0))
    with pytest.raises(PolicyError):
        choose_from_pair((1,), history, explore_rng=random.Random(0), tie_rng=random.Random(0))
    with pytest.raises(ValueError):
        choose_from_pair(
            (1, 1), history,
            explore_rng=random.Random(0), tie_rng=random.Random(0), explore_rate=1.5,
        )


# ---------------------------------------------------------------------------
# should_append：三行规则表
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "recent, first_batch, expected_append, expected_reason",
    [
        (2, 0, True, APPEND_REASON_YES),                 # 本轮全错且上次有成功 → 补原题
        (0, 0, False, APPEND_REASON_ALL_WRONG_AGAIN),    # 本轮全错且上次也全错 → 换题
        (2, 1, False, APPEND_REASON_HAS_PASS),           # 本轮已有通过 → 换题
        (4, 4, False, APPEND_REASON_HAS_PASS),           # 全对也算已有通过 → 换题
    ],
)
def test_should_append_table(recent, first_batch, expected_append, expected_reason):
    h = TaskHistory(initial=recent, recent=recent, passed=recent, attempts=4)
    dec = should_append(h, first_batch)
    assert dec.append is expected_append
    assert dec.reason == expected_reason


def test_should_append_rejects_bad_passes():
    h = TaskHistory(initial=2, recent=2, passed=2, attempts=4)
    with pytest.raises(ValueError):
        should_append(h, 5)
    with pytest.raises(ValueError):
        should_append(h, -1)


# ---------------------------------------------------------------------------
# 历史更新
# ---------------------------------------------------------------------------


def test_update_first_batch_creates_and_updates_history():
    # 新题（首轮建历史）：四份只建历史，计入成本
    assert update_first_batch(None, 2) == TaskHistory(initial=2, recent=2, passed=2, attempts=4)
    # 已有历史：initial 不变，recent 改成本次通过数，passed/attempts 累加
    h = update_first_batch(TaskHistory(initial=2, recent=2, passed=2, attempts=4), 0)
    assert h == TaskHistory(initial=2, recent=0, passed=2, attempts=8)
    with pytest.raises(ValueError):
        update_first_batch(None, 5)


def test_update_append_keeps_recent_and_initial():
    h = update_append(TaskHistory(initial=2, recent=0, passed=2, attempts=8), 1)
    assert h == TaskHistory(initial=2, recent=0, passed=3, attempts=12)


def test_history_validates_invariants():
    with pytest.raises(ValueError):
        TaskHistory(initial=5, recent=0, passed=0, attempts=4)
    with pytest.raises(ValueError):
        TaskHistory(initial=0, recent=0, passed=0, attempts=3)   # attempts 得是 4 的倍数
    with pytest.raises(ValueError):
        TaskHistory(initial=0, recent=0, passed=5, attempts=4)   # passed 不能超过 attempts


# ---------------------------------------------------------------------------
# 两条必须手算通过的路径（文档 07 节）
# ---------------------------------------------------------------------------


def test_hand_computed_path_append():
    """补采路径：甲 2/4、乙 4/4；关探索选甲；0/4 且上次有成功 → 补原题；1/8 → 3/12、recent=0。"""
    history = {
        101: TaskHistory(initial=2, recent=2, passed=2, attempts=4),  # 甲
        102: TaskHistory(initial=4, recent=4, passed=4, attempts=4),  # 乙
        103: TaskHistory(initial=1, recent=1, passed=1, attempts=4),  # 丙（第二对）
        104: TaskHistory(initial=3, recent=3, passed=3, attempts=4),  # 丁（第二对）
    }
    pair1, _pair2 = (101, 102), (103, 104)
    streams = dict(explore_rng=random.Random(1224), tie_rng=random.Random(1224), explore_rate=0.0)

    # 1) 关闭探索：甲 2/4 → 0.5 分 > 乙 4/4 → 0 分，优先甲
    sel = choose_from_pair(pair1, history, MODE_CUMULATIVE, **streams)
    assert sel.task_id == 101
    assert sel.reason == SELECT_REASON_EXPLOIT

    # 2) 甲本轮首批全错（0/4）：上次首批有成功（recent=2>0）→ 补原题四份
    dec = should_append(history[101], 0)
    assert dec.append is True
    assert dec.reason == APPEND_REASON_YES

    # 3) 追加四份成功 1 份 → 本轮 1/8；累计 3/12；recent 变 0；initial 保持 2
    updated = update_first_batch(history[101], 0)
    updated = update_append(updated, 1)
    assert updated == TaskHistory(initial=2, recent=0, passed=3, attempts=12)
    assert (updated.passed, updated.attempts) == (3, 12)

    # 4) 这一块共消耗 8 份（4 + 4）
    assert updated.attempts - history[101].attempts == BLOCK_SIZE
    # 5) 乙和跳过的第二对都不得更新；输入的历史对象本身也不被修改
    assert history[101] == TaskHistory(initial=2, recent=2, passed=2, attempts=4)
    assert history[102] == TaskHistory(initial=4, recent=4, passed=4, attempts=4)
    assert history[103] == TaskHistory(initial=1, recent=1, passed=1, attempts=4)
    assert history[104] == TaskHistory(initial=3, recent=3, passed=3, attempts=4)


def test_hand_computed_path_switch_topic():
    """换题路径：甲上次与本次首批都全错 → 不追加，换到丙；甲 0/4、丙 2/4，两个独立的四份组。"""
    history = {
        101: TaskHistory(initial=0, recent=0, passed=0, attempts=4),  # 甲：上次首批全错
        102: TaskHistory(initial=4, recent=4, passed=4, attempts=4),  # 乙：与甲一对，两题得分都是 0
        103: TaskHistory(initial=1, recent=1, passed=1, attempts=4),  # 丙：第二对，得分 0.25
        104: TaskHistory(initial=4, recent=4, passed=4, attempts=4),  # 丁：第二对，得分 0
    }
    # 1) 第一对平局（甲 0 分、乙 0 分），平局流 Random(1) 首个值 0.134 < 0.5 → 选甲
    sel1 = choose_from_pair(
        (101, 102), history, MODE_CUMULATIVE,
        explore_rng=random.Random(1224), tie_rng=random.Random(1), explore_rate=0.0,
    )
    assert sel1.task_id == 101
    assert sel1.reason == SELECT_REASON_TIE

    # 2) 甲本轮首批又全错（0/4），上次首批也全错（recent=0）→ 不追加，换题
    dec = should_append(history[101], 0)
    assert dec.append is False
    assert dec.reason == APPEND_REASON_ALL_WRONG_AGAIN

    # 3) 换到第二对：丙 0.25 分 > 丁 0 分 → 选丙
    sel2 = choose_from_pair(
        (103, 104), history, MODE_CUMULATIVE,
        explore_rng=random.Random(1224), tie_rng=random.Random(1224), explore_rate=0.0,
    )
    assert sel2.task_id == 103
    assert sel2.reason == SELECT_REASON_EXPLOIT

    # 4) 更新历史：甲本轮 0/4（累计 0/8，recent 仍 0）；丙本轮 2/4（累计 3/8，recent=2）
    jia = update_first_batch(history[101], 0)
    bing = update_first_batch(history[103], 2)
    assert jia == TaskHistory(initial=0, recent=0, passed=0, attempts=8)
    assert bing == TaskHistory(initial=1, recent=2, passed=3, attempts=8)

    # 5) 两个独立的四份组：本块消耗 4 + 4 = 8 份；乙、丁未被选中，历史不变
    assert (jia.attempts - history[101].attempts) + (bing.attempts - history[103].attempts) == BLOCK_SIZE
    assert history[102] == TaskHistory(initial=4, recent=4, passed=4, attempts=4)
    assert history[104] == TaskHistory(initial=4, recent=4, passed=4, attempts=4)


# ---------------------------------------------------------------------------
# 候选抽取
# ---------------------------------------------------------------------------


def test_draw_candidates_distinct_and_reproducible():
    pool = list(range(601, 620))
    a = draw_candidates(pool, random.Random(1224))
    b = draw_candidates(pool, random.Random(1224))
    assert a == b                       # 同种子可复现
    assert len(a) == 4 and len(set(a)) == 4  # 四道不同的题
    assert set(a) <= set(pool)
    # 输入顺序不影响结果（内部先排序去重）
    assert draw_candidates(reversed(pool), random.Random(1224)) == a
    assert draw_candidates(set(pool), random.Random(1224)) == a
    # 换种子结果不同
    assert draw_candidates(pool, random.Random(1225)) != a
    with pytest.raises(PolicyError):
        draw_candidates([1, 2, 3], random.Random(0))  # 题池不够 4 道
