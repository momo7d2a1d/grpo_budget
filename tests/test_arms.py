"""阶段 3：多臂（E1–E6）决策层的离线测试（不碰 torch / 模型）。

- ARM_CONFIGS / STRATEGY_VERSIONS 与文档 10 节逐条对应；
- 各臂随机流的构成与种子派生（E1 与阶段 2 同规则）；
- run_ab_block（A / A+B 的预算块）：候选→选题→B 决策→追加/换题→更新历史，
  用假的 run_visit 注入结果，验证：
  * 每块恒为 8 份；
  * E6：首批全错且上次有成功 → 追加（同访问同组 8 份、跳过第二对、recent 归 0、attempts=12）；
  * E6：上次也全错 → 换题；本轮有通过 → 换题（两个独立四份组）；
  * E4（B 关闭）：总是两题四份，不追加；
  * E5（均匀选 pair）：选题原因恒为 explore_random。
"""

from __future__ import annotations

import random

import pytest

from budget.policy import (
    APPEND_REASON_ALL_WRONG_AGAIN,
    APPEND_REASON_HAS_PASS,
    APPEND_REASON_YES,
    MODE_CUMULATIVE,
    MODE_FIXED,
    SELECT_REASON_EXPLORE,
    TaskHistory,
)
from budget.rollout import derive_seed
from budget.trainer import (
    ARM_CONFIGS,
    SAMPLES_PER_VISIT,
    STRATEGY_VERSIONS,
    arm_streams,
    coverage_order,
    coverage_step_tasks,
    history_sample_seed,
    peek_next_block_tasks,
    run_ab_block,
)

POOL = list(range(601, 620))   # 19 道题的小题池


def _hist_all(pool, passes=2) -> dict[int, TaskHistory]:
    """给题池每题一个初始历史（4 份里通过 passes 份）。"""
    return {t: TaskHistory(initial=passes, recent=passes, passed=passes, attempts=4) for t in pool}


def _fake_visit(outcomes):
    """造一个假的 run_visit：按调用顺序返回给定的 passes（并生成假记录）。"""
    calls = []
    queue = list(outcomes)

    def run_visit(task_id, n_slots, slot_offset):
        passes = queue.pop(0)
        recs = [
            {"task_id": task_id, "slot": slot_offset + j, "reward": 1.0 if j < passes else 0.0}
            for j in range(n_slots)
        ]
        calls.append((task_id, n_slots, slot_offset))
        return recs, passes

    return run_visit, calls


# ---------------------------------------------------------------------------
# 臂配置与随机流
# ---------------------------------------------------------------------------


def test_arm_configs_match_doc_section_10():
    assert ARM_CONFIGS["E1"] == {
        "selection": "uniform_block", "mode": None, "append": False, "history": False, "block_tasks": 2,
    }
    assert ARM_CONFIGS["E2"]["selection"] == "uniform_block" and ARM_CONFIGS["E2"]["block_tasks"] == 1
    assert ARM_CONFIGS["E3"]["mode"] == MODE_FIXED and not ARM_CONFIGS["E3"]["append"] and ARM_CONFIGS["E3"]["history"]
    assert ARM_CONFIGS["E4"]["mode"] == MODE_CUMULATIVE and not ARM_CONFIGS["E4"]["append"] and ARM_CONFIGS["E4"]["history"]
    assert ARM_CONFIGS["E5"]["selection"] == "uniform_pair" and ARM_CONFIGS["E5"]["append"]
    assert ARM_CONFIGS["E6"]["selection"] == "A" and ARM_CONFIGS["E6"]["mode"] == MODE_CUMULATIVE
    assert ARM_CONFIGS["E6"]["append"] is True
    assert set(STRATEGY_VERSIONS) == {"E1", "E2", "E3", "E4", "E5", "E6"}
    assert len(set(STRATEGY_VERSIONS.values())) == 6     # 每臂一个策略版本


def test_arm_streams_shapes_and_e1_backward_rule():
    e1 = arm_streams(17, "E1")
    assert list(e1) == ["sampler"]
    # E1 的 sampler 种子与阶段 2 完全同规则（同 seed 可复现 smoke17 的取样）
    ref = random.Random(derive_seed(17, "train-sampler", "E1"))
    assert e1["sampler"].getstate() == ref.getstate()

    a = arm_streams(17, "E4")
    assert sorted(a) == ["candidate", "explore", "tie"]
    assert a["candidate"].getstate() != a["explore"].getstate()
    # 换臂换种子：E4 与 E6 的候选流不同
    assert a["candidate"].getstate() != arm_streams(17, "E6")["candidate"].getstate()


def test_coverage_order_and_step_tasks():
    pool = list(range(10))
    order = coverage_order(17, "E1", pool)
    assert sorted(order) == pool
    assert order == coverage_order(17, "E1", pool)
    assert order != coverage_order(29, "E1", pool)
    seen = set()
    chosen, rev = coverage_step_tasks(order, seen, 17, 1)
    assert chosen == order[:4] and not rev
    seen.update(chosen)
    chosen2, rev2 = coverage_step_tasks(order, seen, 17, 2)
    assert chosen2 == order[4:8] and not rev2
    seen.update(chosen2)
    chosen3, rev3 = coverage_step_tasks(order, seen, 17, 3)
    assert len(chosen3) == 4 and len(set(chosen3)) == 4
    assert set(order[8:]) <= set(chosen3) and len(rev3) == 2
    assert rev3 <= seen and not (set(order[8:]) & rev3)


def test_coverage_full_pool_takes_30_steps():
    pool = list(range(600, 719))
    assert len(pool) == 119
    order = coverage_order(17, "E1", pool)
    seen: set[int] = set()
    revisits = 0
    for step in range(1, 31):
        chosen, rev = coverage_step_tasks(order, seen, 17, step)
        assert len(chosen) == 4 and len(set(chosen)) == 4
        revisits += len(rev)
        seen.update(chosen)
    assert len(seen) == 119 and revisits == 1


def test_history_sample_seed_deterministic_and_distinct():
    s = history_sample_seed(17, 786, 0)
    assert s == history_sample_seed(17, 786, 0)
    assert 0 <= s < 2**63
    assert s != history_sample_seed(17, 786, 1)      # 换序号
    assert s != history_sample_seed(17, 602, 0)      # 换题
    assert s != history_sample_seed(29, 786, 0)      # 换种子
    # 与臂无关：同 seed 下 E3–E6 共享同一份首轮历史
    assert history_sample_seed(17, 786, 0) == history_sample_seed(17, 786, 0)


def test_peek_next_block_tasks_does_not_consume_state():
    rngs = arm_streams(17, "E4")
    before = rngs["candidate"].getstate()
    peek = peek_next_block_tasks(ARM_CONFIGS["E4"], rngs, POOL)
    assert len(peek) == 4 and len(set(peek)) == 4
    assert rngs["candidate"].getstate() == before    # 不消耗状态

    e1_rngs = arm_streams(17, "E1")
    assert len(peek_next_block_tasks(ARM_CONFIGS["E1"], e1_rngs, POOL)) == 2
    assert len(peek_next_block_tasks(ARM_CONFIGS["E2"], e1_rngs, POOL)) == 1


# ---------------------------------------------------------------------------
# run_ab_block：A / A+B 的预算块
# ---------------------------------------------------------------------------


def test_e6_append_when_first_batch_all_wrong_and_recent_success():
    cfg = ARM_CONFIGS["E6"]
    hist = _hist_all(POOL, passes=2)
    visit, calls = _fake_visit([0, 1])     # 首批 0/4；追加 4 份里 1 份通过
    res = run_ab_block(
        arm_cfg=cfg, step=1, block_idx=0, hist_view=hist,
        rngs=arm_streams(17, "E6"), pool_ids=POOL, run_visit=visit,
    )
    t1 = res["records"][0]["task_id"]
    assert res["append"] is True
    assert res["decision_reason"] == APPEND_REASON_YES
    assert res["select_reason2"] is None                    # 跳过第二对，不再选第二题
    assert calls == [(t1, 4, 0), (t1, 4, 4)]                # 只调两次 run_visit，都同一题
    recs = res["records"]
    assert len(recs) == 8
    assert {r["group_id"] for r in recs} == {recs[0]["visit_id"]}   # 八份同一访问组
    assert [r["slot"] for r in recs] == list(range(8))
    # 历史：recent 归 0、累计 2+1=3 / attempts=12；其它题不变
    assert hist[t1] == TaskHistory(initial=2, recent=0, passed=3, attempts=12)
    assert all(hist[t] == TaskHistory(2, 2, 2, 4) for t in POOL if t != t1)


def test_e6_switch_when_all_wrong_again():
    cfg = ARM_CONFIGS["E6"]
    hist = {t: TaskHistory(initial=2, recent=0, passed=2, attempts=4) for t in POOL}  # 上次也全错
    visit, calls = _fake_visit([0, 0])
    res = run_ab_block(
        arm_cfg=cfg, step=1, block_idx=0, hist_view=hist,
        rngs=arm_streams(17, "E6"), pool_ids=POOL, run_visit=visit,
    )
    t1 = res["records"][0]["task_id"]
    t2 = res["records"][4]["task_id"]
    assert res["append"] is False
    assert res["decision_reason"] == APPEND_REASON_ALL_WRONG_AGAIN
    assert t2 != t1 and res["select_reason2"] is not None
    assert calls == [(t1, 4, 0), (t2, 4, 0)]
    # 两个独立的四份组
    assert res["records"][0]["visit_id"] != res["records"][4]["visit_id"]
    assert {r["group_id"] for r in res["records"][:4]} == {res["records"][0]["visit_id"]}
    assert {r["group_id"] for r in res["records"][4:]} == {res["records"][4]["visit_id"]}
    # 两题各自 update_first_batch：本轮全错 → recent=0，attempts 8
    assert hist[t1] == TaskHistory(2, 0, 2, 8)
    assert hist[t2] == TaskHistory(2, 0, 2, 8)


def test_e6_switch_when_first_batch_has_pass():
    cfg = ARM_CONFIGS["E6"]
    hist = _hist_all(POOL, passes=2)
    visit, calls = _fake_visit([1, 2])
    res = run_ab_block(
        arm_cfg=cfg, step=1, block_idx=0, hist_view=hist,
        rngs=arm_streams(17, "E6"), pool_ids=POOL, run_visit=visit,
    )
    t1 = res["records"][0]["task_id"]
    t2 = res["records"][4]["task_id"]
    assert res["append"] is False and res["decision_reason"] == APPEND_REASON_HAS_PASS
    assert t2 != t1 and len(calls) == 2
    assert hist[t1] == TaskHistory(2, 1, 3, 8)     # recent=1 份通过
    assert hist[t2] == TaskHistory(2, 2, 4, 8)     # 第二题本轮 2/4


def test_e4_b_disabled_never_appends_even_if_all_wrong():
    cfg = ARM_CONFIGS["E4"]
    hist = _hist_all(POOL, passes=2)
    visit, calls = _fake_visit([0, 1])
    res = run_ab_block(
        arm_cfg=cfg, step=1, block_idx=0, hist_view=hist,
        rngs=arm_streams(17, "E4"), pool_ids=POOL, run_visit=visit,
    )
    t1 = res["records"][0]["task_id"]
    t2 = res["records"][4]["task_id"]
    assert res["append"] is False
    assert res["decision_reason"] is None         # B 关闭：没有追加决策
    assert len(calls) == 2 and calls[0][2] == 0 and calls[1][2] == 0
    assert t2 != t1
    assert hist[t1] == TaskHistory(2, 0, 2, 8)     # 本轮全错：recent=0
    assert res["select_reason1"] in ("exploit_higher_score", "explore_random", "exploit_tie_random")


def test_e5_uniform_pair_always_explore_reason():
    cfg = ARM_CONFIGS["E5"]
    hist = _hist_all(POOL, passes=2)
    visit, _calls = _fake_visit([2, 2])
    res = run_ab_block(
        arm_cfg=cfg, step=1, block_idx=0, hist_view=hist,
        rngs=arm_streams(17, "E5"), pool_ids=POOL, run_visit=visit,
    )
    assert res["select_reason1"] == SELECT_REASON_EXPLORE     # 均匀选 pair：explore_rate=1.0
    assert res["select_reason2"] == SELECT_REASON_EXPLORE
    assert res["append"] is False and res["decision_reason"] == APPEND_REASON_HAS_PASS


def test_block_always_8_samples_all_arms_and_seeds():
    # 预算守恒：任意 arm、任意结果组合，一块恒为 8 份（两个四份组，或一个八份组）
    for arm in ("E3", "E4", "E5", "E6"):
        for seed in (1, 2, 3):
            hist = _hist_all(POOL, passes=2)
            rngs = arm_streams(seed, arm)
            r = random.Random(seed * 100 + 7)

            def rv(tid, n, off, _r=r):
                passes = _r.choice([0, 1, 2, 4])
                return (
                    [{"task_id": tid, "slot": off + j, "reward": 1.0 if j < passes else 0.0} for j in range(n)],
                    passes,
                )

            res = run_ab_block(
                arm_cfg=ARM_CONFIGS[arm], step=1, block_idx=0, hist_view=hist,
                rngs=rngs, pool_ids=POOL, run_visit=rv,
            )
            assert len(res["records"]) == 8
            assert len({r["group_id"] for r in res["records"]}) in (1, 2)


def test_ab_block_reproducible_with_same_seed():
    def _run_once():
        hist = _hist_all(POOL, passes=2)
        visit, _ = _fake_visit([0, 1])
        return run_ab_block(
            arm_cfg=ARM_CONFIGS["E6"], step=1, block_idx=0, hist_view=hist,
            rngs=arm_streams(17, "E6"), pool_ids=POOL, run_visit=visit,
        )

    a, b = _run_once(), _run_once()
    assert [r["task_id"] for r in a["records"]] == [r["task_id"] for r in b["records"]]
    assert a["decision_reason"] == b["decision_reason"] == APPEND_REASON_YES
    assert a["select_reason1"] == b["select_reason1"]
